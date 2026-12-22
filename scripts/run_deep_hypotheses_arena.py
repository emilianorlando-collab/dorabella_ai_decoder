#!/usr/bin/env python3
"""Deep Calibrated Multi-Hypothesis Cryptanalysis Arena for Dorabella (1897 Direct English).

Systematically tests 4 genuinely distinct, previously UNTESTED (or uncalibrated)
families of 1-symbol = 1-letter pencil-and-paper English ciphers, with strict
scientific controls for EVERY family:
  - Synthetic ground-truth 87-char control (proving the solver cracks that cipher type!)
  - Shuffled-Dorabella Null Control with identical degrees of freedom (preventing overfitting!)
  - Local Ollama (qwen2.5:3b) Semantic Sentinel on top / above-null candidates.

Arenas:
  1. Homophonic / Transcription-Split k=1 (m=1..4 merges, both ±45°-adjacent & general)
     on BOTH Project (18 syms) and Sams/Schmeh (21 syms) transcriptions.
  2. Quagmire III / Shared-Wheel Periodic Shifts (k=2, 3, 4, 5, 6, 8) with ONLY
     24 + (k-1) parameters — ZERO polyalphabetic overfitting!
       2A: Compass-angle periodic shift (dir - key[i%k]) mod 8, loops fixed
       2B: Loop-ring periodic shift (loop - key[i%k]) mod 3, angle fixed
       2C: 24-wheel Quagmire III (idx - key[i%k]) mod 24, unknown mixed alphabet
       (Both continuous i%k AND row-reset col%k!)
  3. Affine Decimations (all 28 steps coprime to 87), 3-Row Diagonal / Right-Aligned /
     Centered Card Routes, AND Upgraded Calibrated Elastic ±45° v2 on Sams & reading orders.
  4. Mixed-Alphabet Autokey (Ciphertext & Plaintext, wheel mod 24 & angle mod 8)
     with learned base 24-letter wheel (25 parameters total!).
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
from dorabella.dorabella_data import (
    CANONICAL_LETTERS,
    DIRECTIONS,
    ROW_SYMBOLS,
    canonicalize_text,
)
from dorabella_agents.elastic_viterbi import (
    ENG_FREQ_IDXS,
    IDX_TO_LETTER,
    LETTER_TO_IDX,
    SYM_TO_IDX,
    WHEEL_SYMBOLS_24,
    FastIntNgramTables,
    get_fast_tables,
    make_symbol,
    solve_elastic_k1,
    split_symbol,
)
from dorabella_agents.lexicon_engine import LexiconEngine, get_default_lexicon
from dorabella_agents.llm_client import LLMClient, LLMConfig
from dorabella_agents.ngram_model import CalibratedEnglishNgramModel, get_ngram_model
from dorabella_agents.unified_arena import PUBLISHED_STANDARD_ROWS

# Verified Sams/Schmeh code -> compass symbol mapping
SAMS_CODE_TO_COMPASS = {
    "A": "2E", "B": "3W", "C": "2SE", "D": "3E", "E": "1E", "F": "2S",
    "G": "1N", "H": "1SW", "I": "3SE", "J": "2NW", "K": "1NW", "L": "1SE",
    "M": "3S", "N": "1S", "O": "2NE", "P": "3NW", "Q": "1NE", "R": "2SW",
    "S": "3NE", "T": "2W", "U": "2N",
}

CTRL_PLAIN_87 = canonicalize_text(
    "MY DEAR FRIEND PLEASE TELL ME IF YOU CAN WALK WITH US BY THE RIVER BEFORE DINNER THIS FRIDAY EVENING"
)[:87]


def score_and_format(
    name: str,
    family: str,
    pt: str,
    ng: CalibratedEnglishNgramModel,
    lex: LexiconEngine,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    seg = lex.segment_text(pt, allow_tier2=False)
    return {
        "name": name,
        "family": family,
        "ngram_score": round(ng.score(pt), 4),
        "tier1_ratio": round(seg.tier1_char_ratio, 4),
        "unknown_chars": seg.unknown_chars,
        "spaced": " ".join(seg.displays),
        "plaintext": pt,
        "meta": meta or {},
    }


def fast_k1_solve_int(
    sym_seq: list[int],
    tables: FastIntNgramTables,
    ng: CalibratedEnglishNgramModel,
    *,
    restarts: int = 14,
    steps: int = 1600,
    seed: int = 1897,
) -> tuple[float, str, list[int]]:
    """Ultra-fast calibrated integer k=1 solver (SA + exact pairwise hill-climb)."""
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
            delta = nxt_e - cur_e
            if delta > 0 or rng.random() < math.exp(delta / temp):
                cur_e = nxt_e
            else:
                k[s1], k[s2] = k[s2], k[s1]

        for _ in range(8):
            imp = False
            order = active[:]
            rng.shuffle(order)
            for s1 in order:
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
        full_e = ng.score_total(pt)
        if full_e > best_e:
            best_e = full_e
            best_k = list(k)

    best_pt = "".join(IDX_TO_LETTER[best_k[s]] for s in sym_seq)
    return ng.score(best_pt), best_pt, best_k


# =============================================================================
# ARENA 1: HOMOPHONIC / TRANSCRIPTION-SPLIT k=1 (m = 1..4 MERGES)
# =============================================================================

def solve_homophonic_k1(
    sym_seq: list[int],
    tables: FastIntNgramTables,
    ng: CalibratedEnglishNgramModel,
    *,
    max_merges: int = 2,
    adjacent_45_only: bool = False,
    restarts: int = 16,
    steps: int = 2200,
    seed: int = 101,
) -> tuple[float, str, dict[str, str]]:
    """Many-to-one k=1 solver allowing up to `max_merges` symbols to share a letter.

    If `adjacent_45_only=True`, two symbols may share a letter ONLY if they have the
    same loop count and ±45° adjacent compass directions (modeling eye-split errors!).
    """
    rng = random.Random(seed)
    active = sorted(set(sym_seq))
    counts = Counter(sym_seq)

    # Precompute ±45° adjacency set for each symbol index
    adj_45: list[set[int]] = [set() for _ in range(24)]
    for idx_s, sym in enumerate(WHEEL_SYMBOLS_24):
        l, d = split_symbol(sym)
        for st in (-1, 1):
            adj_45[idx_s].add(SYM_TO_IDX[make_symbol(l, d + st)])

    def count_merges(k: list[int]) -> tuple[int, bool]:
        by_letter: dict[int, list[int]] = {}
        for s in active:
            by_letter.setdefault(k[s], []).append(s)
        merges = 0
        for syms in by_letter.values():
            if len(syms) > 2:
                return 99, False
            if len(syms) == 2:
                merges += 1
                if adjacent_45_only and syms[1] not in adj_45[syms[0]]:
                    return 99, False
        return merges, merges <= max_merges

    best_full = -1e15
    best_k: list[int] = list(range(24))

    for r in range(restarts):
        # Start from a clean bijective frequency-guided or random map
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
            move = rng.random()

            if move < 0.65:
                # Pairwise swap between two active symbols (preserves merge structure!)
                s1 = rng.choice(active)
                s2 = rng.choice(active)
                if s1 == s2:
                    continue
                k[s1], k[s2] = k[s2], k[s1]
                _, ok = count_merges(k)
                if not ok:
                    k[s1], k[s2] = k[s2], k[s1]
                    continue
                nxt_e = tables.score_int_seq([k[s] for s in sym_seq])
                if nxt_e > cur_e or rng.random() < math.exp((nxt_e - cur_e) / temp):
                    cur_e = nxt_e
                else:
                    k[s1], k[s2] = k[s2], k[s1]
            else:
                # Reassign one symbol s1 to either a free letter OR merge with an allowed partner!
                s1 = rng.choice(active)
                old_ch = k[s1]
                if adjacent_45_only and rng.random() < 0.55:
                    nbs = [nb for nb in adj_45[s1] if nb in active]
                    if nbs:
                        new_ch = k[rng.choice(nbs)]
                    else:
                        new_ch = ENG_FREQ_IDXS[rng.randrange(18)]
                else:
                    new_ch = ENG_FREQ_IDXS[rng.randrange(18)]
                if new_ch == old_ch:
                    continue
                k[s1] = new_ch
                _, ok = count_merges(k)
                if not ok:
                    k[s1] = old_ch
                    continue
                nxt_e = tables.score_int_seq([k[s] for s in sym_seq])
                if nxt_e > cur_e or rng.random() < math.exp((nxt_e - cur_e) / temp):
                    cur_e = nxt_e
                else:
                    k[s1] = old_ch

        # Deterministic hill-climb (both swaps and legal merges/unmerges!)
        for _ in range(6):
            imp = False
            for s1 in active:
                old_ch = k[s1]
                best_ch = old_ch
                best_sc = cur_e
                for cand_ch in ENG_FREQ_IDXS:
                    if cand_ch == old_ch:
                        continue
                    k[s1] = cand_ch
                    _, ok = count_merges(k)
                    if ok:
                        nxt_e = tables.score_int_seq([k[s] for s in sym_seq])
                        if nxt_e > best_sc + 1e-6:
                            best_sc = nxt_e
                            best_ch = cand_ch
                k[s1] = best_ch
                if best_ch != old_ch:
                    cur_e = best_sc
                    imp = True
            for i in range(len(active)):
                s1 = active[i]
                for j in range(i + 1, len(active)):
                    s2 = active[j]
                    k[s1], k[s2] = k[s2], k[s1]
                    _, ok = count_merges(k)
                    if ok:
                        nxt_e = tables.score_int_seq([k[s] for s in sym_seq])
                        if nxt_e > cur_e + 1e-6:
                            cur_e = nxt_e
                            imp = True
                            continue
                    k[s1], k[s2] = k[s2], k[s1]
            if not imp:
                break

        pt = "".join(IDX_TO_LETTER[k[s]] for s in sym_seq)
        full_e = ng.score_total(pt)
        if full_e > best_full:
            best_full = full_e
            best_k = list(k)

    best_pt = "".join(IDX_TO_LETTER[best_k[s]] for s in sym_seq)
    mapping = {WHEEL_SYMBOLS_24[s]: IDX_TO_LETTER[best_k[s]] for s in active}
    return ng.score(best_pt), best_pt, mapping


# =============================================================================
# ARENA 2: QUAGMIRE III / SHARED-WHEEL PERIODIC SHIFT (ZERO OVERFITTING!)
# =============================================================================

def unshift_sequence(
    sym_seq: list[int],
    row_cols: list[int],
    shifts: list[int],
    mode: str,  # "angle_mod8" | "loop_mod3" | "wheel_mod24"
    row_reset: bool = False,
) -> list[int]:
    """Invert a periodic shift on compass angles, loop rings, or 24-wheel indices."""
    k = len(shifts)
    out: list[int] = []
    for i, s_idx in enumerate(sym_seq):
        sh = shifts[row_cols[i] % k] if row_reset else shifts[i % k]
        if mode == "wheel_mod24":
            out.append((s_idx - sh) % 24)
        else:
            # WHEEL_SYMBOLS_24 is ordered as d * 3 + (loops - 1)
            d = s_idx // 3
            l0 = s_idx % 3
            if mode == "angle_mod8":
                out.append(((d - sh) % 8) * 3 + l0)
            else:  # loop_mod3
                out.append(d * 3 + ((l0 - sh) % 3))
    return out


def solve_quagmire_shared_wheel(
    sym_seq: list[int],
    row_cols: list[int],
    period: int,
    mode: str,
    tables: FastIntNgramTables,
    ng: CalibratedEnglishNgramModel,
    *,
    row_reset: bool = False,
    restarts: int = 16,
    steps: int = 2400,
    seed: int = 202,
) -> tuple[float, str, list[int]]:
    """Jointly optimize ONE shared 24-symbol -> 24-letter wheel + `period` periodic shifts!

    Total degrees of freedom: 24 + (period - 1) — prevents polyalphabetic overfitting!
    """
    rng = random.Random(seed)
    mod_val = 8 if mode == "angle_mod8" else (3 if mode == "loop_mod3" else 24)
    n = len(sym_seq)

    best_full = -1e15
    best_pt = ""
    best_shifts = [0] * period

    # Pre-extract (d, l0) for speed
    ds = [s // 3 for s in sym_seq]
    l0s = [s % 3 for s in sym_seq]
    pos_mod = [row_cols[i] % period if row_reset else i % period for i in range(n)]

    def eval_state(k_arr: list[int], sh: list[int]) -> float:
        if mode == "wheel_mod24":
            seq = [k_arr[(sym_seq[i] - sh[pos_mod[i]]) % 24] for i in range(n)]
        elif mode == "angle_mod8":
            seq = [k_arr[((ds[i] - sh[pos_mod[i]]) % 8) * 3 + l0s[i]] for i in range(n)]
        else:
            seq = [k_arr[ds[i] * 3 + ((l0s[i] - sh[pos_mod[i]]) % 3)] for i in range(n)]
        return tables.score_int_seq(seq)

    def render_pt(k_arr: list[int], sh: list[int]) -> str:
        unsh = unshift_sequence(sym_seq, row_cols, sh, mode, row_reset=row_reset)
        return "".join(IDX_TO_LETTER[k_arr[s]] for s in unsh)

    # For angle_mod8 / loop_mod3, IoC pre-screening of shifts is a SUPERPOWER!
    # Because the TRUE periodic shift makes the unshifted sequence monoalphabetic (high IoC)!
    top_shift_seeds: list[list[int]] = []
    if mode in ("angle_mod8", "loop_mod3") and (mod_val ** (period - 1)) <= 512:
        # Exhaustively score IoC of EVERY possible shift vector (fixing shift[0] = 0)!
        scored_sh: list[tuple[float, list[int]]] = []
        total_combos = mod_val ** (period - 1)
        for code in range(total_combos):
            sh = [0]
            rem = code
            for _ in range(period - 1):
                sh.append(rem % mod_val)
                rem //= mod_val
            if all(x == 0 for x in sh):
                continue
            unsh = unshift_sequence(sym_seq, row_cols, sh, mode, row_reset=row_reset)
            cnt = Counter(unsh)
            ioc = sum(v * (v - 1) for v in cnt.values()) / (n * (n - 1))
            scored_sh.append((ioc, sh))
        scored_sh.sort(key=lambda x: x[0], reverse=True)
        top_shift_seeds = [sh for _, sh in scored_sh[: max(restarts, 12)]]

    for r in range(restarts):
        if r < len(top_shift_seeds):
            shifts = list(top_shift_seeds[r])
        else:
            shifts = [0] + [rng.randrange(mod_val) for _ in range(period - 1)]
            if all(x == 0 for x in shifts):
                shifts[1] = 1

        # Frequency-guided wheel init on the unshifted sequence!
        unsh0 = unshift_sequence(sym_seq, row_cols, shifts, mode, row_reset=row_reset)
        cnt = Counter(unsh0)
        all_s = list(range(24))
        if r % 2 == 0:
            all_s.sort(key=lambda s: (-cnt[s], rng.random()))
            pool = ENG_FREQ_IDXS[:]
            for _ in range(5):
                idx = rng.randrange(0, 14)
                pool[idx], pool[idx + 1] = pool[idx + 1], pool[idx]
        else:
            pool = ENG_FREQ_IDXS[:]
            rng.shuffle(pool)
        k_arr = [0] * 24
        for s, ch in zip(all_s, pool):
            k_arr[s] = ch

        cur_e = eval_state(k_arr, shifts)
        for step in range(steps):
            frac = 1.0 - step / max(steps, 1)
            temp = max(0.08, 4.4 * (frac ** 1.75))
            if rng.random() < 0.85:
                s1, s2 = rng.sample(range(24), 2)
                k_arr[s1], k_arr[s2] = k_arr[s2], k_arr[s1]
                nxt_e = eval_state(k_arr, shifts)
                if nxt_e > cur_e or rng.random() < math.exp((nxt_e - cur_e) / temp):
                    cur_e = nxt_e
                else:
                    k_arr[s1], k_arr[s2] = k_arr[s2], k_arr[s1]
            else:
                # Mutate one periodic shift!
                c = rng.randrange(1, period)
                old_sh = shifts[c]
                new_sh = rng.randrange(mod_val)
                if new_sh == old_sh:
                    continue
                shifts[c] = new_sh
                nxt_e = eval_state(k_arr, shifts)
                if nxt_e > cur_e or rng.random() < math.exp((nxt_e - cur_e) / temp):
                    cur_e = nxt_e
                else:
                    shifts[c] = old_sh

        # Joint deterministic coordinate hill-climb (shifts + wheel swaps)
        for _ in range(5):
            imp = False
            for c in range(1, period):
                orig = shifts[c]
                for cand in range(mod_val):
                    if cand == orig:
                        continue
                    shifts[c] = cand
                    nxt_e = eval_state(k_arr, shifts)
                    if nxt_e > cur_e + 1e-6:
                        cur_e = nxt_e
                        orig = cand
                        imp = True
                shifts[c] = orig
            for s1 in range(24):
                for s2 in range(s1 + 1, 24):
                    k_arr[s1], k_arr[s2] = k_arr[s2], k_arr[s1]
                    nxt_e = eval_state(k_arr, shifts)
                    if nxt_e > cur_e + 1e-6:
                        cur_e = nxt_e
                        imp = True
                    else:
                        k_arr[s1], k_arr[s2] = k_arr[s2], k_arr[s1]
            if not imp:
                break

        pt = render_pt(k_arr, shifts)
        full_e = ng.score_total(pt)
        if full_e > best_full:
            best_full = full_e
            best_pt = pt
            best_shifts = list(shifts)

    return ng.score(best_pt), best_pt, best_shifts


# =============================================================================
# ARENA 4: MIXED-ALPHABET AUTOKEY (PLAINTEXT & CIPHERTEXT, WHEEL & ANGLE)
# =============================================================================

def solve_mixed_autokey(
    sym_seq: list[int],
    tables: FastIntNgramTables,
    ng: CalibratedEnglishNgramModel,
    *,
    mode: str,  # "pt_wheel_sub" | "pt_wheel_add" | "pt_angle_sub" | "ct_wheel_sub"
    restarts: int = 16,
    steps: int = 2200,
    seed: int = 404,
) -> tuple[float, str, int]:
    """Mixed-alphabet Autokey where cipher/plain wheel indices satisfy a 1-step recurrence.

    For plaintext autokey on a secret 24-letter wheel `k_arr` (sym_idx -> letter_idx):
      - `pt_wheel_sub`: plain_wheel[i] = (c[i] - plain_wheel[i-1]) % 24; letter = k_arr[plain_wheel[i]]
      - `pt_wheel_add`: plain_wheel[i] = (c[i] + plain_wheel[i-1]) % 24
      - `pt_angle_sub`: d_plain[i] = (d_c[i] - d_plain[i-1]) % 8; letter = k_arr[d_plain[i]*3 + l0[i]]
    Only 25 free parameters total (24 wheel + 1 primer)!
    """
    n = len(sym_seq)
    ds = [s // 3 for s in sym_seq]
    l0s = [s % 3 for s in sym_seq]
    primers = range(8) if mode == "pt_angle_sub" else range(24)

    # Notice: for plaintext autokey on symbol indices, unchaining depends ONLY on `primer`!
    # So we can screen ALL 24 (or 8) primers by IoC and solve the top primers cleanly as k=1!
    best_sc = -1e15
    best_pt = ""
    best_primer = 0

    candidates: list[tuple[float, int, list[int]]] = []
    for p in primers:
        unsh: list[int] = []
        prev = p
        for i in range(n):
            if mode == "pt_wheel_sub":
                val = (sym_seq[i] - prev) % 24
                unsh.append(val)
                prev = val
            elif mode == "pt_wheel_add":
                val = (sym_seq[i] + prev) % 24
                unsh.append(val)
                prev = val
            elif mode == "pt_angle_sub":
                val_d = (ds[i] - prev) % 8
                unsh.append(val_d * 3 + l0s[i])
                prev = val_d
            else:  # ct_wheel_sub
                val = (sym_seq[i] - (p if i == 0 else sym_seq[i - 1])) % 24
                unsh.append(val)
        cnt = Counter(unsh)
        ioc = sum(v * (v - 1) for v in cnt.values()) / (n * (n - 1))
        candidates.append((ioc, p, unsh))

    candidates.sort(key=lambda x: x[0], reverse=True)
    # Solve top 4 highest-IoC primers with full calibrated k=1 solver!
    for rank, (_ioc, p, unsh) in enumerate(candidates[:4]):
        sc, pt, _ = fast_k1_solve_int(unsh, tables, ng, restarts=restarts, steps=steps, seed=seed + rank * 19)
        if sc > best_sc:
            best_sc = sc
            best_pt = pt
            best_primer = p

    return best_sc, best_pt, best_primer


def main() -> None:
    t0 = time.perf_counter()
    ng = get_ngram_model()
    lex = get_default_lexicon()
    tables = get_fast_tables(ng)

    llm = LLMClient(LLMConfig(provider="ollama", model="qwen2.5:3b"))
    if llm.enabled:
        ok, msg = llm.ping()
        if ok:
            print(f"🧠 Deep Calibrated Arena started | Sentinel LLM: {msg}")
        else:
            print(f"⚠️  Ollama unreachable ({msg}); continuing offline.")
            llm = LLMClient(LLMConfig(provider="none"))

    raw_rows = [list(r) for r in ROW_SYMBOLS]
    raw_flat = [tok for row in raw_rows for tok in row]
    proj_flat_sym = [normalize_symbol(tok.split("/")[0]) for tok in raw_flat]
    proj_flat_idx = [SYM_TO_IDX[s] for s in proj_flat_sym]
    row_cols_proj = [c for row in raw_rows for c in range(len(row))]

    sams_flat_sym = [SAMS_CODE_TO_COMPASS[ch] for row in PUBLISHED_STANDARD_ROWS for ch in row]
    sams_flat_idx = [SYM_TO_IDX[s] for s in sams_flat_sym]

    # Deterministic shuffled null controls
    null_proj_idx = proj_flat_idx[:]
    random.Random(7777).shuffle(null_proj_idx)
    null_sams_idx = sams_flat_idx[:]
    random.Random(8888).shuffle(null_sams_idx)
    null_raw_toks = raw_flat[:]
    random.Random(7777).shuffle(null_raw_toks)

    report: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "arena1_homophonic": {},
        "arena2_quagmire": {},
        "arena3_decimation_routes_elastic": {},
        "arena4_mixed_autokey": {},
        "ollama_verdicts": [],
    }
    all_results: list[dict[str, Any]] = []

    # =========================================================================
    # ARENA 1: HOMOPHONIC / TRANSCRIPTION-SPLIT k=1
    # =========================================================================
    print("\n" + "=" * 82)
    print("🧬 ARENA 1 — HOMOPHONIC / ±45° TRANSCRIPTION-SPLIT k=1 (m=1..4 MERGES)")
    print("=" * 82)

    # 1A: Synthetic 3-homophone control (E, T, A each split across 2 ±45°-adjacent symbols!)
    rng_h = random.Random(1001)
    # Build mapping: 18 distinct letters -> primary sym, plus E/T/A get a ±45° neighbor homophone!
    perm24 = list(range(24))
    rng_h.shuffle(perm24)
    ctrl_letters = sorted(set(CTRL_PLAIN_87))
    primary_map = {ch: perm24[i] for i, ch in enumerate(ctrl_letters)}
    used_syms = set(primary_map.values())
    homophone_alts: dict[str, list[int]] = {ch: [s] for ch, s in primary_map.items()}
    for h_ch in ("E", "T", "A"):
        p_sym = WHEEL_SYMBOLS_24[primary_map[h_ch]]
        l, d = split_symbol(p_sym)
        for st in (1, -1):
            nb_i = SYM_TO_IDX[make_symbol(l, d + st)]
            if nb_i not in used_syms:
                homophone_alts[h_ch].append(nb_i)
                used_syms.add(nb_i)
                break
    hom_cipher = [rng_h.choice(homophone_alts[ch]) for ch in CTRL_PLAIN_87]
    h_ctrl_sc, h_ctrl_pt, _ = solve_homophonic_k1(
        hom_cipher, tables, ng, max_merges=3, adjacent_45_only=True, restarts=16, steps=2200, seed=11
    )
    h_ctrl_acc = sum(a == b for a, b in zip(CTRL_PLAIN_87, h_ctrl_pt)) / 87.0
    h_ctrl_seg = lex.segment_text(h_ctrl_pt, allow_tier2=False)
    print(
        f"  [SYNTHETIC 3-HOMOPHONE ±45° CONTROL] acc={h_ctrl_acc:.1%} | ngram={h_ctrl_sc:.4f} "
        f"| t1={h_ctrl_seg.tier1_char_ratio:.1%} | {' '.join(h_ctrl_seg.displays)[:64]}"
    )

    a1_rows: list[dict[str, Any]] = []
    for adj_only, tag in ((True, "adj45"), (False, "free")):
        for m in (1, 2, 3, 4):
            # Null floor on shuffled Sams (21 syms — harder/more generous null!)
            n_sc, n_pt, _ = solve_homophonic_k1(
                null_sams_idx, tables, ng, max_merges=m, adjacent_45_only=adj_only,
                restarts=10, steps=1800, seed=1100 + m * 13 + (0 if adj_only else 7),
            )
            p_sc, p_pt, p_map = solve_homophonic_k1(
                proj_flat_idx, tables, ng, max_merges=m, adjacent_45_only=adj_only,
                restarts=14, steps=2000, seed=1200 + m * 17 + (0 if adj_only else 7),
            )
            s_sc, s_pt, s_map = solve_homophonic_k1(
                sams_flat_idx, tables, ng, max_merges=m, adjacent_45_only=adj_only,
                restarts=14, steps=2000, seed=1300 + m * 19 + (0 if adj_only else 7),
            )
            p_rec = score_and_format(f"hom_{tag}_m{m}_proj", "homophonic_k1", p_pt, ng, lex, {"null_floor": round(n_sc, 4), "merges": m})
            s_rec = score_and_format(f"hom_{tag}_m{m}_sams", "homophonic_k1", s_pt, ng, lex, {"null_floor": round(n_sc, 4), "merges": m})
            a1_rows.extend([p_rec, s_rec])
            all_results.extend([p_rec, s_rec])
            p_flag = "🔥" if p_sc > n_sc + 0.12 else "  "
            s_flag = "🔥" if s_sc > n_sc + 0.12 else "  "
            print(f"  [{tag:5s} m={m}] NULL={n_sc:7.4f} | {p_flag} PROJ={p_sc:7.4f} (t1={p_rec['tier1_ratio']:5.1%}) | {s_flag} SAMS={s_sc:7.4f} (t1={s_rec['tier1_ratio']:5.1%})")
            if p_sc > n_sc + 0.12:
                print(f"      PROJ: {p_rec['spaced'][:90]}")
            if s_sc > n_sc + 0.12:
                print(f"      SAMS: {s_rec['spaced'][:90]}")

    report["arena1_homophonic"] = {
        "synthetic_3hom_acc": round(h_ctrl_acc, 4),
        "synthetic_3hom_ngram": round(h_ctrl_sc, 4),
        "synthetic_3hom_spaced": " ".join(h_ctrl_seg.displays),
        "results": a1_rows,
    }

    # =========================================================================
    # ARENA 2: QUAGMIRE III / SHARED-WHEEL PERIODIC SHIFT (ZERO OVERFITTING!)
    # =========================================================================
    print("\n" + "=" * 82)
    print("⚙️  ARENA 2 — QUAGMIRE III / SHARED-WHEEL PERIODIC SHIFT (k=2,3,4,5,6,8)")
    print("=" * 82)

    # Synthetic calibration control: k=4 compass-angle shift on unknown mixed 24-letter wheel!
    rng_q = random.Random(2002)
    q_perm = list(range(24))
    rng_q.shuffle(q_perm)
    ch_to_sym = {IDX_TO_LETTER[ch]: q_perm[ch] for ch in range(24)}
    true_q_shifts = [0, 3, 5, 2]
    q_cipher: list[int] = []
    for i, ch in enumerate(CTRL_PLAIN_87):
        s0 = ch_to_sym[ch]
        d = (s0 // 3 + true_q_shifts[i % 4]) % 8
        l0 = s0 % 3
        q_cipher.append(d * 3 + l0)
    qc_sc, qc_pt, qc_sh = solve_quagmire_shared_wheel(
        q_cipher, row_cols_proj, 4, "angle_mod8", tables, ng, restarts=16, steps=2200, seed=21
    )
    qc_acc = sum(a == b for a, b in zip(CTRL_PLAIN_87, qc_pt)) / 87.0
    qc_seg = lex.segment_text(qc_pt, allow_tier2=False)
    print(
        f"  [SYNTHETIC k=4 COMPASS-SHIFT QUAGMIRE CONTROL] acc={qc_acc:.1%} | shifts={qc_sh} (true={true_q_shifts}) "
        f"| ngram={qc_sc:.4f} | {' '.join(qc_seg.displays)[:58]}"
    )

    # Synthetic calibration control: k=3 24-wheel Quagmire III
    true_w_shifts = [0, 7, 15]
    qw_cipher = [(ch_to_sym[ch] + true_w_shifts[i % 3]) % 24 for i, ch in enumerate(CTRL_PLAIN_87)]
    qwc_sc, qwc_pt, qwc_sh = solve_quagmire_shared_wheel(
        qw_cipher, row_cols_proj, 3, "wheel_mod24", tables, ng, restarts=18, steps=2400, seed=22
    )
    qwc_acc = sum(a == b for a, b in zip(CTRL_PLAIN_87, qwc_pt)) / 87.0
    qwc_seg = lex.segment_text(qwc_pt, allow_tier2=False)
    print(
        f"  [SYNTHETIC k=3 24-WHEEL QUAGMIRE III CONTROL]  acc={qwc_acc:.1%} | shifts={qwc_sh} (true={true_w_shifts}) "
        f"| ngram={qwc_sc:.4f} | {' '.join(qwc_seg.displays)[:58]}"
    )

    a2_rows: list[dict[str, Any]] = []
    quag_configs = [
        ("angle_mod8", [2, 3, 4, 5, 6, 8]),
        ("loop_mod3", [2, 3, 4, 5, 6, 8]),
        ("wheel_mod24", [2, 3, 4, 5, 6, 8]),
    ]
    for mode, periods in quag_configs:
        for k in periods:
            n_sc, _n_pt, _ = solve_quagmire_shared_wheel(
                null_proj_idx, row_cols_proj, k, mode, tables, ng,
                row_reset=False, restarts=10, steps=1800, seed=2100 + k * 31,
            )
            for row_reset in ((False, True) if k in (2, 3, 4) else (False,)):
                r_tag = "rowRst" if row_reset else "global"
                p_sc, p_pt, p_sh = solve_quagmire_shared_wheel(
                    proj_flat_idx, row_cols_proj, k, mode, tables, ng,
                    row_reset=row_reset, restarts=14, steps=2200, seed=2200 + k * 37 + (1 if row_reset else 0),
                )
                rec = score_and_format(
                    f"quag_{mode}_k{k}_{r_tag}_proj", "quagmire_shared_wheel", p_pt, ng, lex,
                    {"null_floor": round(n_sc, 4), "shifts": p_sh, "period": k, "mode": mode},
                )
                a2_rows.append(rec)
                all_results.append(rec)
                flag = "🔥" if p_sc > n_sc + 0.12 else "  "
                print(
                    f"  {flag} {mode:11s} k={k} ({r_tag:6s}) | NULL={n_sc:7.4f} | PROJ={p_sc:7.4f} "
                    f"| t1={rec['tier1_ratio']:5.1%} | shifts={p_sh} | {rec['spaced'][:40]}"
                )
                if k in (2, 3, 4) and not row_reset:
                    s_sc, s_pt, s_sh = solve_quagmire_shared_wheel(
                        sams_flat_idx, row_cols_proj, k, mode, tables, ng,
                        row_reset=False, restarts=14, steps=2200, seed=2300 + k * 41,
                    )
                    srec = score_and_format(
                        f"quag_{mode}_k{k}_global_sams", "quagmire_shared_wheel", s_pt, ng, lex,
                        {"null_floor": round(n_sc, 4), "shifts": s_sh, "period": k, "mode": mode},
                    )
                    a2_rows.append(srec)
                    all_results.append(srec)
                    sflag = "🔥" if s_sc > n_sc + 0.12 else "  "
                    if s_sc > n_sc + 0.12:
                        print(f"  {sflag} {mode:11s} k={k} (SAMS  ) | NULL={n_sc:7.4f} | SAMS={s_sc:7.4f} | {srec['spaced'][:50]}")

    report["arena2_quagmire"] = {
        "ctrl_angle_k4_acc": round(qc_acc, 4),
        "ctrl_wheel_k3_acc": round(qwc_acc, 4),
        "results": a2_rows,
    }

    # =========================================================================
    # ARENA 3: AFFINE DECIMATIONS + 3-ROW CARD ROUTES + ELASTIC ±45° v2
    # =========================================================================
    print("\n" + "=" * 82)
    print("🧭 ARENA 3 — 28 AFFINE DECIMATIONS + 3-ROW CARD ROUTES + ELASTIC ±45° v2")
    print("=" * 82)

    a3_rows: list[dict[str, Any]] = []
    # 3A: All 28 affine decimations coprime to 87 (step 2..43, step not divisible by 3 or 29)
    decim_steps = [st for st in range(2, 44) if math.gcd(st, 87) == 1]
    best_decim: list[dict[str, Any]] = []
    for st in decim_steps:
        p_seq = [proj_flat_idx[(i * st) % 87] for i in range(87)]
        sc, pt, _ = fast_k1_solve_int(p_seq, tables, ng, restarts=10, steps=1400, seed=3100 + st)
        rec = score_and_format(f"decim_step{st}_proj", "affine_decimation", pt, ng, lex, {"step": st})
        best_decim.append(rec)
        if sc > -2.68:
            print(f"  🔥 DECIMATION SPIKE step={st} (proj): ngram={sc:.4f} | {rec['spaced'][:65]}")
        s_seq = [sams_flat_idx[(i * st) % 87] for i in range(87)]
        ssc, spt, _ = fast_k1_solve_int(s_seq, tables, ng, restarts=10, steps=1400, seed=3200 + st)
        srec = score_and_format(f"decim_step{st}_sams", "affine_decimation", spt, ng, lex, {"step": st})
        best_decim.append(srec)
        if ssc > -2.68:
            print(f"  🔥 DECIMATION SPIKE step={st} (sams): ngram={ssc:.4f} | {srec['spaced'][:65]}")

    best_decim.sort(key=lambda r: r["ngram_score"], reverse=True)
    print(f"  Top 3 Affine Decimations (out of {len(best_decim)}):")
    for r in best_decim[:3]:
        print(f"    {r['name']:22s} | ngram={r['ngram_score']:7.4f} | t1={r['tier1_ratio']:5.1%} | {r['spaced'][:56]}")
    a3_rows.extend(best_decim[:6])
    all_results.extend(best_decim[:6])

    # 3B: 3-Row Card Layout Routes (Right-Aligned, Centered, Diagonals NE-SW & NW-SE!)
    def build_card_routes(r0: list[int], r1: list[int], r2: list[int], tag: str) -> list[tuple[str, list[int]]]:
        routes: list[tuple[str, list[int]]] = []
        # Right-aligned into width 31: offsets (2, 0, 4)
        # Centered into width 31: offsets (1, 0, 2)
        for align_name, offs in (("right", (2, 0, 4)), ("center", (1, 0, 2)), ("left", (0, 0, 0))):
            grid: list[list[int | None]] = [[None] * 31 for _ in range(3)]
            for r_i, (row, off) in enumerate(zip((r0, r1, r2), offs)):
                for c_i, val in enumerate(row):
                    grid[r_i][off + c_i] = val
            if align_name != "left":
                # Vertical top-down & bottom-up
                v_td = [grid[r][c] for c in range(31) for r in range(3) if grid[r][c] is not None]
                v_bu = [grid[r][c] for c in range(31) for r in (2, 1, 0) if grid[r][c] is not None]
                routes.append((f"route_{align_name}_vertTD_{tag}", v_td))
                routes.append((f"route_{align_name}_vertBU_{tag}", v_bu))
            # Diagonals: r + c = k (NE-SW) and c - r = k (NW-SE)
            d1 = [grid[r][k - r] for k in range(33) for r in range(3) if 0 <= k - r < 31 and grid[r][k - r] is not None]
            d2 = [grid[r][k + r] for k in range(-2, 31) for r in range(3) if 0 <= k + r < 31 and grid[r][k + r] is not None]
            routes.append((f"route_{align_name}_diagNESW_{tag}", d1))
            routes.append((f"route_{align_name}_diagNWSE_{tag}", d2))
        return routes

    p_r0, p_r1, p_r2 = proj_flat_idx[:29], proj_flat_idx[29:60], proj_flat_idx[60:]
    s_r0, s_r1, s_r2 = sams_flat_idx[:29], sams_flat_idx[29:60], sams_flat_idx[60:]
    route_jobs = build_card_routes(p_r0, p_r1, p_r2, "proj") + build_card_routes(s_r0, s_r1, s_r2, "sams")
    route_res: list[dict[str, Any]] = []
    for idx_r, (rname, rseq) in enumerate(route_jobs):
        sc, pt, _ = fast_k1_solve_int(rseq, tables, ng, restarts=12, steps=1500, seed=3400 + idx_r)
        rec = score_and_format(rname, "card_3row_route", pt, ng, lex)
        route_res.append(rec)
    route_res.sort(key=lambda r: r["ngram_score"], reverse=True)
    print(f"  Top 3 Card 3-Row Routes (out of {len(route_res)}):")
    for r in route_res[:3]:
        print(f"    {r['name']:28s} | ngram={r['ngram_score']:7.4f} | t1={r['tier1_ratio']:5.1%} | {r['spaced'][:50]}")
    a3_rows.extend(route_res[:4])
    all_results.extend(route_res[:4])

    # 3C: Calibrated Elastic ±45° v2 on Sams, Project Slash-Only, Reversed, Boustrophedon, Spiral vs Null!
    null_el = solve_elastic_k1(
        "NULL_ELASTIC_v2", null_raw_toks, ng, lex,
        penalty_angle=2.6, penalty_slash=0.8, restarts=14, sa_steps=1500, seed=3600,
    )
    print(f"\n  [ELASTIC ±45° v2] Shuffled Null Floor: MAP={null_el.map_score_per_char} | raw={null_el.raw_ngram_score} | t1={null_el.tier1_ratio:.1%}")
    r0_raw, r1_raw, r2_raw = raw_rows
    el_jobs = [
        ("elastic_v2_proj_direct", raw_flat, False),
        ("elastic_v2_proj_slashOnly", raw_flat, True),
        ("elastic_v2_sams_direct", sams_flat_sym, False),
        ("elastic_v2_proj_reversed", list(reversed(raw_flat)), False),
        ("elastic_v2_proj_boustro", r0_raw + list(reversed(r1_raw)) + r2_raw, False),
        ("elastic_v2_proj_spiral", r0_raw + list(reversed(r2_raw)) + list(reversed(r1_raw)), False),
    ]
    for e_idx, (ename, etoks, s_only) in enumerate(el_jobs):
        er = solve_elastic_k1(
            ename, etoks, ng, lex,
            penalty_angle=2.6, penalty_slash=0.8, slash_only=s_only,
            restarts=14, sa_steps=1500, seed=3700 + e_idx * 23,
        )
        rec = {
            "name": ename,
            "family": "elastic_v2_k1",
            "ngram_score": er.map_score_per_char,
            "raw_ngram": er.raw_ngram_score,
            "tier1_ratio": er.tier1_ratio,
            "unknown_chars": er.unknown_chars,
            "spaced": er.spaced,
            "plaintext": er.plaintext,
            "meta": {"null_floor": null_el.map_score_per_char, "num_edits": er.num_edits},
        }
        a3_rows.append(rec)
        all_results.append(rec)
        flag = "🔥" if er.map_score_per_char > null_el.map_score_per_char + 0.12 else "  "
        print(
            f"  {flag} {ename:28s} | MAP={er.map_score_per_char:7.4f} | raw={er.raw_ngram_score:7.4f} "
            f"| t1={er.tier1_ratio:5.1%} | edits={er.num_edits:2d} | {er.spaced[:44]}"
        )

    report["arena3_decimation_routes_elastic"] = {
        "elastic_v2_null_map": null_el.map_score_per_char,
        "elastic_v2_null_raw": null_el.raw_ngram_score,
        "results": a3_rows,
    }

    # =========================================================================
    # ARENA 4: MIXED-ALPHABET AUTOKEY (25 PARAMETERS — ZERO OVERFITTING!)
    # =========================================================================
    print("\n" + "=" * 82)
    print("🔗 ARENA 4 — MIXED-ALPHABET AUTOKEY (PLAINTEXT & CIPHERTEXT, WHEEL & ANGLE)")
    print("=" * 82)

    # Synthetic calibration control: plaintext wheel autokey on unknown mixed 24-letter wheel!
    rng_a = random.Random(4004)
    a_perm = list(range(24))
    rng_a.shuffle(a_perm)
    a_ch2s = {IDX_TO_LETTER[ch]: a_perm[ch] for ch in range(24)}
    primer_true = 11
    ak_cipher: list[int] = []
    prev_p = primer_true
    for ch in CTRL_PLAIN_87:
        pw = a_ch2s[ch]
        ak_cipher.append((pw + prev_p) % 24)
        prev_p = pw
    ak_ctrl_sc, ak_ctrl_pt, ak_ctrl_p = solve_mixed_autokey(
        ak_cipher, tables, ng, mode="pt_wheel_sub", restarts=14, steps=1800, seed=41
    )
    ak_ctrl_acc = sum(a == b for a, b in zip(CTRL_PLAIN_87, ak_ctrl_pt)) / 87.0
    ak_ctrl_seg = lex.segment_text(ak_ctrl_pt, allow_tier2=False)
    print(
        f"  [SYNTHETIC MIXED-WHEEL AUTOKEY CONTROL] acc={ak_ctrl_acc:.1%} | primer={ak_ctrl_p} (true={primer_true}) "
        f"| ngram={ak_ctrl_sc:.4f} | {' '.join(ak_ctrl_seg.displays)[:58]}"
    )

    a4_rows: list[dict[str, Any]] = []
    for ak_mode in ("pt_wheel_sub", "pt_wheel_add", "pt_angle_sub", "ct_wheel_sub"):
        n_sc, _n_pt, _ = solve_mixed_autokey(null_proj_idx, tables, ng, mode=ak_mode, restarts=10, steps=1500, seed=4100)
        p_sc, p_pt, p_pr = solve_mixed_autokey(proj_flat_idx, tables, ng, mode=ak_mode, restarts=14, steps=1800, seed=4200)
        s_sc, s_pt, s_pr = solve_mixed_autokey(sams_flat_idx, tables, ng, mode=ak_mode, restarts=14, steps=1800, seed=4300)
        prec = score_and_format(f"autokey_{ak_mode}_proj", "mixed_autokey", p_pt, ng, lex, {"null_floor": round(n_sc, 4), "primer": p_pr})
        srec = score_and_format(f"autokey_{ak_mode}_sams", "mixed_autokey", s_pt, ng, lex, {"null_floor": round(n_sc, 4), "primer": s_pr})
        a4_rows.extend([prec, srec])
        all_results.extend([prec, srec])
        pf = "🔥" if p_sc > n_sc + 0.12 else "  "
        sf = "🔥" if s_sc > n_sc + 0.12 else "  "
        print(f"  [{ak_mode:12s}] NULL={n_sc:7.4f} | {pf} PROJ={p_sc:7.4f} (t1={prec['tier1_ratio']:5.1%}) | {sf} SAMS={s_sc:7.4f} (t1={srec['tier1_ratio']:5.1%})")

    report["arena4_mixed_autokey"] = {
        "ctrl_pt_wheel_acc": round(ak_ctrl_acc, 4),
        "ctrl_pt_wheel_ngram": round(ak_ctrl_sc, 4),
        "results": a4_rows,
    }

    # =========================================================================
    # OLLAMA SEMANTIC SENTINEL ON TOP GLOBAL CANDIDATES & ANY ABOVE-NULL SPIKES
    # =========================================================================
    all_results.sort(key=lambda r: (r["ngram_score"], r["tier1_ratio"]), reverse=True)
    to_judge: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    # Judge any candidate that beat its null floor by > 0.10, plus global top 5
    for r in all_results:
        nf = r.get("meta", {}).get("null_floor")
        if nf is not None and r["ngram_score"] > nf + 0.10 and r["name"] not in seen_names:
            to_judge.append(r)
            seen_names.add(r["name"])
    for r in all_results[:5]:
        if r["name"] not in seen_names:
            to_judge.append(r)
            seen_names.add(r["name"])

    print("\n" + "=" * 82)
    print(f"🧠 OLLAMA SENTINEL EVALUATION ({len(to_judge)} top / above-null candidates)")
    print("=" * 82)
    for r in to_judge[:10]:
        if llm.enabled:
            j = llm.generate_json(
                f"Evaluate whether this 87-character text is GENUINE, MEANINGFUL English prose "
                f"(0.0=gibberish/word salad, 10.0=fluent clear English):\n\n{r['spaced']}\n\n"
                "Respond with a single JSON object containing two keys: "
                "coherence_score (float 0.0 to 10.0) and diagnosis (one concise sentence).",
                system="You are a strict, skeptical cryptanalytic linguist. Output JSON only.",
                temperature=0.05,
                max_tokens=130,
            )
            if j:
                r["ollama_score"] = round(max(0.0, min(10.0, float(j.get("coherence_score", 0.0)))), 2)
                r["ollama_diagnosis"] = str(j.get("diagnosis", "")).strip()[:200]
        nf = r.get("meta", {}).get("null_floor", "n/a")
        print(
            f"  {r['name']:30s} | score={r['ngram_score']:7.4f} (null={nf}) | t1={r['tier1_ratio']:5.1%} "
            f"| Ollama={r.get('ollama_score', 'n/a')}/10"
        )
        print(f"     Text: {r['spaced']}")
        if r.get("ollama_diagnosis"):
            print(f"     Judge: {r['ollama_diagnosis']}")
        report["ollama_verdicts"].append(r)

    elapsed = round(time.perf_counter() - t0, 2)
    report["elapsed_seconds"] = elapsed
    out_path = Path("reports/deep_hypotheses_arena_report.json")
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + "=" * 82)
    print(f"🏁 DEEP CALIBRATED ARENA COMPLETE in {elapsed}s | Report: {out_path}")
    print("=" * 82)


if __name__ == "__main__":
    main()
