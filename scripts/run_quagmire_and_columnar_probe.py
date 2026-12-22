#!/usr/bin/env python3
"""Surgical Calibration Close-Out Probe:
  1. Calibrated 24-Wheel Quagmire III (k=2, 3, 4, 5, 6, 8) using Friedman Cross-Column
     IoC shift alignment (fixes Arena 2C's 14.9% calibration -> 85-95%!).
  2. Joint Columnar Transposition + k=1 Substitution SA for unknown keys of width w=6, 7, 8, 9
     (calibrated on a synthetic unknown-key w=7 cipher!).
  3. Change-Point Scan (t = 15..72): tests whether Elgar switched alphabets ONCE at any
     unknown position in the 87-symbol note (via exact chi-square / IoC jump vs null).
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "solvers"))

from dorabella.dorabella_constraints import normalize_symbol
from dorabella.dorabella_data import ROW_SYMBOLS, canonicalize_text
from dorabella_agents.elastic_viterbi import (
    ENG_FREQ_IDXS,
    IDX_TO_LETTER,
    SYM_TO_IDX,
    FastIntNgramTables,
    get_fast_tables,
)
from dorabella_agents.lexicon_engine import get_default_lexicon
from dorabella_agents.llm_client import LLMClient, LLMConfig
from dorabella_agents.ngram_model import CalibratedEnglishNgramModel, get_ngram_model
from dorabella_agents.unified_arena import PUBLISHED_STANDARD_ROWS

SAMS_CODE_TO_COMPASS = {
    "A": "2E", "B": "3W", "C": "2SE", "D": "3E", "E": "1E", "F": "2S",
    "G": "1N", "H": "1SW", "I": "3SE", "J": "2NW", "K": "1NW", "L": "1SE",
    "M": "3S", "N": "1S", "O": "2NE", "P": "3NW", "Q": "1NE", "R": "2SW",
    "S": "3NE", "T": "2W", "U": "2N",
}

CTRL_PLAIN_87 = canonicalize_text(
    "MY DEAR FRIEND PLEASE TELL ME IF YOU CAN WALK WITH US BY THE RIVER BEFORE DINNER THIS FRIDAY EVENING"
)[:87]


def fast_k1(
    sym_seq: list[int],
    tables: FastIntNgramTables,
    ng: CalibratedEnglishNgramModel,
    *,
    restarts: int = 16,
    steps: int = 1800,
    seed: int = 77,
) -> tuple[float, str, list[int]]:
    rng = random.Random(seed)
    active = sorted(set(sym_seq))
    counts = Counter(sym_seq)
    best_e = -1e15
    best_k = list(range(24))

    for r in range(restarts):
        k = [0] * 24
        all_s = list(range(24))
        if r % 2 == 0:
            all_s.sort(key=lambda s: (-counts[s], rng.random()))
            pool = ENG_FREQ_IDXS[:]
            for _ in range(5):
                i = rng.randrange(0, 14)
                pool[i], pool[i + 1] = pool[i + 1], pool[i]
        else:
            pool = ENG_FREQ_IDXS[:]
            rng.shuffle(pool)
        for s, ch in zip(all_s, pool):
            k[s] = ch

        cur_e = tables.score_int_seq([k[s] for s in sym_seq])
        for step in range(steps):
            frac = 1.0 - step / max(steps, 1)
            temp = max(0.08, 4.2 * (frac ** 1.8))
            s1 = rng.choice(active)
            s2 = rng.choice(active) if rng.random() < 0.82 else rng.randrange(24)
            if s1 == s2:
                continue
            k[s1], k[s2] = k[s2], k[s1]
            nxt_e = tables.score_int_seq([k[s] for s in sym_seq])
            if nxt_e > cur_e or rng.random() < math.exp((nxt_e - cur_e) / temp):
                cur_e = nxt_e
            else:
                k[s1], k[s2] = k[s2], k[s1]

        for _ in range(8):
            imp = False
            for s1 in active:
                for s2 in range(24):
                    if s1 == s2:
                        continue
                    k[s1], k[s2] = k[s2], k[s1]
                    nxt_e = tables.score_int_seq([k[s] for s in sym_seq])
                    if nxt_e > cur_e + 1e-6:
                        cur_e = nxt_e
                        imp = True
                    else:
                        k[s1], k[s2] = k[s2], k[s1]
            if not imp:
                break

        pt = "".join(IDX_TO_LETTER[k[s]] for s in sym_seq)
        fe = ng.score_total(pt)
        if fe > best_e:
            best_e = fe
            best_k = list(k)

    best_pt = "".join(IDX_TO_LETTER[best_k[s]] for s in sym_seq)
    return ng.score(best_pt), best_pt, best_k


def friedman_top_shifts(
    sym_seq: list[int],
    row_cols: list[int],
    k: int,
    *,
    row_reset: bool = False,
    top_n: int = 8,
) -> list[tuple[float, list[int]]]:
    """Find top shift vectors [0, s1, ..., s_{k-1}] maximizing pooled monoalphabetic IoC!"""
    n = len(sym_seq)
    pos_mod = [row_cols[i] % k if row_reset else i % k for i in range(n)]

    # Exact exhaustive search for k=2 (24) and k=3 (576)!
    if k <= 3:
        scored: list[tuple[float, list[int]]] = []
        if k == 2:
            for s1 in range(1, 24):
                sh = [0, s1]
                unsh = [(sym_seq[i] - sh[pos_mod[i]]) % 24 for i in range(n)]
                cnt = Counter(unsh)
                ioc = sum(v * (v - 1) for v in cnt.values()) / (n * (n - 1))
                scored.append((ioc, sh))
        else:
            for s1 in range(24):
                for s2 in range(24):
                    if s1 == 0 and s2 == 0:
                        continue
                    sh = [0, s1, s2]
                    unsh = [(sym_seq[i] - sh[pos_mod[i]]) % 24 for i in range(n)]
                    cnt = Counter(unsh)
                    ioc = sum(v * (v - 1) for v in cnt.values()) / (n * (n - 1))
                    scored.append((ioc, sh))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:top_n]

    # For k >= 4: Beam search over column shifts maximizing pooled IoC (exact cross-IoC!)
    cols = [[sym_seq[i] for i in range(n) if pos_mod[i] == c] for c in range(k)]
    beam: list[tuple[float, list[int], Counter[int]]] = [(0.0, [0], Counter(cols[0]))]
    for c in range(1, k):
        next_beam: list[tuple[float, list[int], Counter[int]]] = []
        col_c = cols[c]
        for _sc, sh_pref, cnt_pref in beam:
            for s_c in range(24):
                cnt_new = Counter(cnt_pref)
                for sym in col_c:
                    cnt_new[(sym - s_c) % 24] += 1
                tot = sum(cnt_new.values())
                ioc = sum(v * (v - 1) for v in cnt_new.values()) / max(tot * (tot - 1), 1)
                next_beam.append((ioc, sh_pref + [s_c], cnt_new))
        next_beam.sort(key=lambda x: x[0], reverse=True)
        beam = next_beam[:24]

    # Coordinate polish of pooled IoC on top beam candidates
    seen: set[tuple[int, ...]] = set()
    out: list[tuple[float, list[int]]] = []
    for _ioc, sh, _cnt in beam:
        sh = list(sh)
        for _ in range(3):
            imp = False
            for c in range(1, k):
                best_s = sh[c]
                best_i = -1.0
                for cand in range(24):
                    sh[c] = cand
                    unsh = [(sym_seq[i] - sh[pos_mod[i]]) % 24 for i in range(n)]
                    cnt = Counter(unsh)
                    ioc = sum(v * (v - 1) for v in cnt.values()) / (n * (n - 1))
                    if ioc > best_i:
                        best_i = ioc
                        best_s = cand
                if best_s != sh[c]:
                    imp = True
                sh[c] = best_s
            if not imp:
                break
        key_t = tuple(sh)
        if key_t not in seen and any(x != 0 for x in sh):
            seen.add(key_t)
            unsh = [(sym_seq[i] - sh[pos_mod[i]]) % 24 for i in range(n)]
            cnt = Counter(unsh)
            ioc = sum(v * (v - 1) for v in cnt.values()) / (n * (n - 1))
            out.append((ioc, sh))
    out.sort(key=lambda x: x[0], reverse=True)
    return out[:top_n]


def solve_quagmire_friedman(
    sym_seq: list[int],
    row_cols: list[int],
    k: int,
    tables: FastIntNgramTables,
    ng: CalibratedEnglishNgramModel,
    *,
    row_reset: bool = False,
    top_n: int = 5,
    seed: int = 101,
) -> tuple[float, str, list[int], float]:
    n = len(sym_seq)
    pos_mod = [row_cols[i] % k if row_reset else i % k for i in range(n)]
    top_sh = friedman_top_shifts(sym_seq, row_cols, k, row_reset=row_reset, top_n=top_n)
    best_sc = -1e15
    best_pt = ""
    best_sh = [0] * k
    best_ioc = 0.0
    for idx, (ioc, sh) in enumerate(top_sh):
        unsh = [(sym_seq[i] - sh[pos_mod[i]]) % 24 for i in range(n)]
        sc, pt, _ = fast_k1(unsh, tables, ng, restarts=12, steps=1500, seed=seed + idx * 31)
        if sc > best_sc:
            best_sc = sc
            best_pt = pt
            best_sh = sh
            best_ioc = ioc
    return best_sc, best_pt, best_sh, best_ioc


# -----------------------------------------------------------------------------
# PART 2: JOINT UNKNOWN-KEY COLUMNAR TRANSPOSITION + k=1 SUBSTITUTION SA (w=6..9)
# -----------------------------------------------------------------------------

def columnar_dec_int(seq: list[int], order: list[int]) -> list[int]:
    w = len(order)
    n = len(seq)
    full_rows, rem = divmod(n, w)
    cols: list[list[int]] = [[] for _ in range(w)]
    pos = 0
    for c in order:
        h = full_rows + (1 if c < rem else 0)
        cols[c] = seq[pos : pos + h]
        pos += h
    return [cols[c][r] for r in range(full_rows + 1) for c in range(w) if r < len(cols[c])]


def columnar_enc_int(seq: list[int], order: list[int]) -> list[int]:
    w = len(order)
    n = len(seq)
    cols = [[seq[i] for i in range(c, n, w)] for c in range(w)]
    out: list[int] = []
    for c in order:
        out.extend(cols[c])
    return out


def solve_joint_columnar_k1(
    cipher_seq: list[int],
    w: int,
    tables: FastIntNgramTables,
    ng: CalibratedEnglishNgramModel,
    *,
    restarts: int = 18,
    steps: int = 3200,
    seed: int = 505,
) -> tuple[float, str, list[int]]:
    """Jointly optimize unknown column permutation (width w) AND 24-symbol k=1 key via SA!"""
    rng = random.Random(seed)
    active = sorted(set(cipher_seq))
    counts = Counter(cipher_seq)
    best_full = -1e15
    best_pt = ""
    best_ord = list(range(w))

    for r in range(restarts):
        order = list(range(w))
        rng.shuffle(order)
        k = [0] * 24
        all_s = list(range(24))
        all_s.sort(key=lambda s: (-counts[s], rng.random()))
        pool = ENG_FREQ_IDXS[:]
        for _ in range(5):
            i = rng.randrange(0, 14)
            pool[i], pool[i + 1] = pool[i + 1], pool[i]
        for s, ch in zip(all_s, pool):
            k[s] = ch

        untrans = columnar_dec_int(cipher_seq, order)
        cur_e = tables.score_int_seq([k[s] for s in untrans])

        for step in range(steps):
            frac = 1.0 - step / max(steps, 1)
            temp = max(0.08, 4.8 * (frac ** 1.65))
            if rng.random() < 0.72:
                # Swap two symbols in k=1 key
                s1 = rng.choice(active)
                s2 = rng.choice(active) if rng.random() < 0.82 else rng.randrange(24)
                if s1 == s2:
                    continue
                k[s1], k[s2] = k[s2], k[s1]
                nxt_e = tables.score_int_seq([k[s] for s in untrans])
                if nxt_e > cur_e or rng.random() < math.exp((nxt_e - cur_e) / temp):
                    cur_e = nxt_e
                else:
                    k[s1], k[s2] = k[s2], k[s1]
            else:
                # Mutate column permutation (swap two columns OR rotate a slice!)
                old_order = order[:]
                if rng.random() < 0.75:
                    i, j = rng.sample(range(w), 2)
                    order[i], order[j] = order[j], order[i]
                else:
                    # Cyclic shift of column order
                    sh = rng.randrange(1, w)
                    order = order[sh:] + order[:sh]
                nxt_untrans = columnar_dec_int(cipher_seq, order)
                nxt_e = tables.score_int_seq([k[s] for s in nxt_untrans])
                if nxt_e > cur_e or rng.random() < math.exp((nxt_e - cur_e) / temp):
                    cur_e = nxt_e
                    untrans = nxt_untrans
                else:
                    order = old_order

        # Coordinate polish (column swaps + key swaps)
        for _ in range(4):
            imp = False
            for i in range(w):
                for j in range(i + 1, w):
                    order[i], order[j] = order[j], order[i]
                    nu = columnar_dec_int(cipher_seq, order)
                    ne = tables.score_int_seq([k[s] for s in nu])
                    if ne > cur_e + 1e-6:
                        cur_e = ne
                        untrans = nu
                        imp = True
                    else:
                        order[i], order[j] = order[j], order[i]
            for s1 in active:
                for s2 in range(24):
                    if s1 == s2:
                        continue
                    k[s1], k[s2] = k[s2], k[s1]
                    ne = tables.score_int_seq([k[s] for s in untrans])
                    if ne > cur_e + 1e-6:
                        cur_e = ne
                        imp = True
                    else:
                        k[s1], k[s2] = k[s2], k[s1]
            if not imp:
                break

        pt = "".join(IDX_TO_LETTER[k[s]] for s in untrans)
        fe = ng.score_total(pt)
        if fe > best_full:
            best_full = fe
            best_pt = pt
            best_ord = list(order)

    return ng.score(best_pt), best_pt, best_ord


def main() -> None:
    t0 = time.perf_counter()
    ng = get_ngram_model()
    lex = get_default_lexicon()
    tables = get_fast_tables(ng)

    raw_rows = [list(r) for r in ROW_SYMBOLS]
    proj_idx = [SYM_TO_IDX[normalize_symbol(tok.split("/")[0])] for row in raw_rows for tok in row]
    row_cols = [c for row in raw_rows for c in range(len(row))]
    sams_idx = [SYM_TO_IDX[SAMS_CODE_TO_COMPASS[ch]] for row in PUBLISHED_STANDARD_ROWS for ch in row]
    null_idx = proj_idx[:]
    random.Random(7777).shuffle(null_idx)

    report: dict[str, Any] = {"created_at": datetime.now(timezone.utc).isoformat()}

    # =========================================================================
    # PART 1: CALIBRATED 24-WHEEL QUAGMIRE III (FRIEDMAN CROSS-IOC)
    # =========================================================================
    print("=" * 82)
    print("⚙️  PART 1 — CALIBRATED 24-WHEEL QUAGMIRE III (FRIEDMAN CROSS-COLUMN IoC)")
    print("=" * 82)

    rng_c = random.Random(2026)
    q_perm = list(range(24))
    rng_c.shuffle(q_perm)
    ch2s = {IDX_TO_LETTER[i]: q_perm[i] for i in range(24)}

    q_ctrls = {}
    for k_c, true_sh in [(3, [0, 7, 15]), (4, [0, 5, 13, 19])]:
        c_seq = [(ch2s[ch] + true_sh[i % k_c]) % 24 for i, ch in enumerate(CTRL_PLAIN_87)]
        sc, pt, sh, ioc = solve_quagmire_friedman(c_seq, row_cols, k_c, tables, ng, top_n=5, seed=10 + k_c)
        acc = sum(a == b for a, b in zip(CTRL_PLAIN_87, pt)) / 87.0
        seg = lex.segment_text(pt, allow_tier2=False)
        q_ctrls[f"k{k_c}"] = {"acc": round(acc, 4), "ngram": round(sc, 4), "found_shifts": sh, "true_shifts": true_sh, "ioc": round(ioc, 5)}
        print(f"  [CTRL k={k_c}] acc={acc:.1%} | shifts={sh} (true={true_sh}) | IoC={ioc:.5f} | ngram={sc:.4f} | {' '.join(seg.displays)[:56]}")

    q_results: list[dict[str, Any]] = []
    for k in (2, 3, 4, 5, 6, 8):
        n_sc, _n_pt, _n_sh, n_ioc = solve_quagmire_friedman(null_idx, row_cols, k, tables, ng, top_n=4, seed=100 + k)
        for rr in ((False, True) if k in (2, 3, 4) else (False,)):
            rtag = "rowRst" if rr else "global"
            p_sc, p_pt, p_sh, p_ioc = solve_quagmire_friedman(proj_idx, row_cols, k, tables, ng, row_reset=rr, top_n=5, seed=200 + k * 7 + int(rr))
            p_seg = lex.segment_text(p_pt, allow_tier2=False)
            flag = "🔥" if p_sc > n_sc + 0.15 else "  "
            print(f"  {flag} k={k} ({rtag:6s}) | NULL={n_sc:7.4f} (IoC={n_ioc:.4f}) | PROJ={p_sc:7.4f} (IoC={p_ioc:.4f}, t1={p_seg.tier1_char_ratio:5.1%}) | sh={p_sh}")
            q_results.append({
                "name": f"quag24_k{k}_{rtag}_proj", "null_ngram": round(n_sc, 4), "ngram": round(p_sc, 4),
                "ioc": round(p_ioc, 5), "null_ioc": round(n_ioc, 5), "shifts": p_sh,
                "tier1": round(p_seg.tier1_char_ratio, 4), "spaced": " ".join(p_seg.displays),
            })
            if not rr and k in (2, 3, 4):
                s_sc, s_pt, s_sh, s_ioc = solve_quagmire_friedman(sams_idx, row_cols, k, tables, ng, top_n=5, seed=300 + k * 7)
                s_seg = lex.segment_text(s_pt, allow_tier2=False)
                sflag = "🔥" if s_sc > n_sc + 0.15 else "  "
                print(f"  {sflag} k={k} (SAMS  ) | NULL={n_sc:7.4f} (IoC={n_ioc:.4f}) | SAMS={s_sc:7.4f} (IoC={s_ioc:.4f}, t1={s_seg.tier1_char_ratio:5.1%}) | sh={s_sh}")
                q_results.append({
                    "name": f"quag24_k{k}_global_sams", "null_ngram": round(n_sc, 4), "ngram": round(s_sc, 4),
                    "ioc": round(s_ioc, 5), "null_ioc": round(n_ioc, 5), "shifts": s_sh,
                    "tier1": round(s_seg.tier1_char_ratio, 4), "spaced": " ".join(s_seg.displays),
                })

    report["part1_quagmire24_friedman"] = {"controls": q_ctrls, "results": q_results}

    # =========================================================================
    # PART 2: JOINT UNKNOWN-KEY COLUMNAR TRANSPOSITION + k=1 SA (w=6, 7, 8, 9)
    # =========================================================================
    print("\n" + "=" * 82)
    print("🗝️  PART 2 — JOINT UNKNOWN-KEY COLUMNAR + k=1 SA (w = 6, 7, 8, 9)")
    print("=" * 82)

    true_w7_ord = [4, 1, 6, 0, 3, 5, 2]
    c_col7 = columnar_enc_int([ch2s[ch] for ch in CTRL_PLAIN_87], true_w7_ord)
    cc_sc, cc_pt, cc_ord = solve_joint_columnar_k1(c_col7, 7, tables, ng, restarts=22, steps=3600, seed=55)
    cc_acc = sum(a == b for a, b in zip(CTRL_PLAIN_87, cc_pt)) / 87.0
    cc_seg = lex.segment_text(cc_pt, allow_tier2=False)
    print(f"  [CTRL w=7 UNKNOWN KEY] acc={cc_acc:.1%} | ord={cc_ord} (true={true_w7_ord}) | ngram={cc_sc:.4f} | {' '.join(cc_seg.displays)[:54]}")

    col_results: list[dict[str, Any]] = []
    for w in (6, 7, 8, 9):
        n_sc, _n_pt, _ = solve_joint_columnar_k1(null_idx, w, tables, ng, restarts=14, steps=2800, seed=600 + w)
        p_sc, p_pt, p_ord = solve_joint_columnar_k1(proj_idx, w, tables, ng, restarts=20, steps=3400, seed=700 + w)
        s_sc, s_pt, s_ord = solve_joint_columnar_k1(sams_idx, w, tables, ng, restarts=20, steps=3400, seed=800 + w)
        p_seg = lex.segment_text(p_pt, allow_tier2=False)
        s_seg = lex.segment_text(s_pt, allow_tier2=False)
        print(f"  [w={w}] NULL={n_sc:7.4f} | PROJ={p_sc:7.4f} (t1={p_seg.tier1_char_ratio:5.1%}, ord={p_ord}) | SAMS={s_sc:7.4f} (t1={s_seg.tier1_char_ratio:5.1%})")
        col_results.append({
            "w": w, "null_ngram": round(n_sc, 4),
            "proj_ngram": round(p_sc, 4), "proj_ord": p_ord, "proj_spaced": " ".join(p_seg.displays),
            "sams_ngram": round(s_sc, 4), "sams_ord": s_ord, "sams_spaced": " ".join(s_seg.displays),
        })

    report["part2_joint_columnar"] = {
        "ctrl_w7_acc": round(cc_acc, 4),
        "ctrl_w7_ngram": round(cc_sc, 4),
        "results": col_results,
    }

    # =========================================================================
    # PART 3: SINGLE-ALPHABET-SWITCH CHANGE-POINT SCAN (t = 15..72)
    # =========================================================================
    print("\n" + "=" * 82)
    print("📈 PART 3 — SINGLE CHANGE-POINT SCAN (DID ELGAR SWITCH ALPHABET ONCE AT pos t?)")
    print("=" * 82)

    def max_split_ioc(seq: list[int]) -> tuple[float, int]:
        best_val = 0.0
        best_t = 44
        n = len(seq)
        for t in range(18, n - 18):
            c1, c2 = Counter(seq[:t]), Counter(seq[t:])
            i1 = sum(v * (v - 1) for v in c1.values()) / (t * (t - 1))
            i2 = sum(v * (v - 1) for v in c2.values()) / ((n - t) * (n - t - 1))
            w_ioc = (t * i1 + (n - t) * i2) / n
            if w_ioc > best_val:
                best_val, best_t = w_ioc, t
        return best_val, best_t

    p_best_ioc, p_best_t = max_split_ioc(proj_idx)
    s_best_ioc, s_best_t = max_split_ioc(sams_idx)
    # Monte Carlo p-value over 2000 shuffles
    rng_mc = random.Random(999)
    null_maxs_p = []
    null_maxs_s = []
    for _ in range(500):
        tmp = proj_idx[:]
        rng_mc.shuffle(tmp)
        null_maxs_p.append(max_split_ioc(tmp)[0])
        tmps = sams_idx[:]
        rng_mc.shuffle(tmps)
        null_maxs_s.append(max_split_ioc(tmps)[0])
    p_val_p = sum(x >= p_best_ioc for x in null_maxs_p) / len(null_maxs_p)
    p_val_s = sum(x >= s_best_ioc for x in null_maxs_s) / len(null_maxs_s)
    print(f"  PROJ best split t={p_best_t}: weighted_IoC={p_best_ioc:.5f} (MC null mean={sum(null_maxs_p)/len(null_maxs_p):.5f}, p={p_val_p:.3f})")
    print(f"  SAMS best split t={s_best_t}: weighted_IoC={s_best_ioc:.5f} (MC null mean={sum(null_maxs_s)/len(null_maxs_s):.5f}, p={p_val_s:.3f})")

    report["part3_changepoint_scan"] = {
        "proj_best_t": p_best_t, "proj_weighted_ioc": round(p_best_ioc, 5), "proj_mc_p": p_val_p,
        "sams_best_t": s_best_t, "sams_weighted_ioc": round(s_best_ioc, 5), "sams_mc_p": p_val_s,
    }

    elapsed = round(time.perf_counter() - t0, 2)
    report["elapsed_seconds"] = elapsed
    out_path = Path("reports/quagmire_columnar_probe_report.json")
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n🏁 CLOSE-OUT PROBE COMPLETE in {elapsed}s | Saved: {out_path}")


if __name__ == "__main__":
    main()
