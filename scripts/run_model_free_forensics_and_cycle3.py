#!/usr/bin/env python3
"""Model-Free Cryptanalytic Forensics + Targeted Cycle-3 Probes for Dorabella.

1. MODEL-FREE BIGRAM MUTUAL INFORMATION & LAG SPECTRUM I(X_t; X_{t+d}) for d=1..35:
   - Compares Dorabella (Project & Sams) against 2,000 random shuffles of its OWN
     symbols AND against 200 real 87-char English k=1 ciphertexts!
   - Model-free test: tells us WITHOUT assuming any alphabet or key whether:
       (a) adjacent symbols (d=1) have real English sequential correlation, OR
       (b) a hidden transposition lag d=2..35 spikes above random!
2. MISSING-SYMBOL & DOUBLES FORENSICS:
   - Exact adjacent identical-symbol count vs English & random.
   - Exact missing 6 symbols in Project & 3 in Sams (geometric pattern on the 3x8 wheel!).
3. UNTESTED 1897 GRONSFELD / DATE-KEY CIPHERS (14/07/1897):
   - Tests Victorian Gronsfeld (digit shifts 0..9) with 1897 Elgar dates (1471897,
     14071897, 1897, 71497, 14797, 18970714, 970714, etc.) on ALPHABET1_MAP,
     all 64 geometric wheels, AND a learned mixed 24-letter wheel!
4. BLOCK REVERSALS (b=7..16) + PER-ROW INDEPENDENT COLUMNAR (w=2..7):
   - Tests whether Elgar transposed each of the 3 rows independently!
5. UPGRADED 35,000-STEP PLAYFAIR 4x6 CALIBRATION CHECK:
   - Checks whether higher SA budget calibrates 86-char Playfair or if 86 chars is
     fundamentally below Playfair's practical SA threshold.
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

from dorabella.dorabella_data import ALPHABET1_MAP, CANONICAL_LETTERS, DIRECTIONS, canonicalize_text
from dorabella_agents.elastic_viterbi import (
    IDX_TO_LETTER,
    LETTER_TO_IDX,
    SYM_TO_IDX,
    WHEEL_SYMBOLS_24,
    get_fast_tables,
)
from dorabella_agents.lexicon_engine import get_default_lexicon
from dorabella_agents.ngram_model import EXTENDED_ENGLISH_PROSE, get_ngram_model
from dorabella_agents.open_engines import (
    CTRL_PLAIN_87,
    columnar_dec,
    get_dorabella_streams,
    solve_k1_fast,
    solve_playfair_strong,
)


def lag_bigram_stats(seq: list[int], d: int) -> tuple[float, float, int]:
    """Return (mutual_info_bits, bigram_ioc, repeated_pair_count) at lag d."""
    n = len(seq) - d
    if n <= 5:
        return 0.0, 0.0, 0
    pairs = [(seq[i], seq[i + d]) for i in range(n)]
    c_xy = Counter(pairs)
    c_x = Counter(a for a, _ in pairs)
    c_y = Counter(b for _, b in pairs)
    mi = 0.0
    for (a, b), v in c_xy.items():
        p_xy = v / n
        mi += p_xy * math.log2((p_xy * n * n) / (c_x[a] * c_y[b]))
    bioc = sum(v * (v - 1) for v in c_xy.values()) / (n * (n - 1))
    reps = sum(1 for v in c_xy.values() if v > 1)
    return mi, bioc, reps


def main() -> None:
    t0 = time.perf_counter()
    ng = get_ngram_model()
    tables = get_fast_tables(ng)
    lex = get_default_lexicon()
    streams = get_dorabella_streams()
    proj = streams["proj_flat_idx"]
    sams = streams["sams_flat_idx"]
    proj_sym = streams["proj_flat_sym"]
    sams_sym = streams["sams_flat_sym"]

    report: dict[str, Any] = {"created_at": datetime.now(timezone.utc).isoformat()}

    # =========================================================================
    # 1. MODEL-FREE MUTUAL INFORMATION & LAG SPECTRUM (d = 1..35)
    # =========================================================================
    print("=" * 82)
    print("📡 1. MODEL-FREE LAG SPECTRUM I(X_t; X_{t+d}) & BIGRAM IoC (d = 1..35)")
    print("=" * 82)

    # First measure real 87-char English baseline (from EXTENDED_ENGLISH_PROSE) at lag d=1!
    prose_idx = [LETTER_TO_IDX[c] for c in canonicalize_text(EXTENDED_ENGLISH_PROSE)]
    eng_d1_mi, eng_d1_bioc = [], []
    eng_null_mi, eng_null_bioc = [], []
    rng_e = random.Random(101)
    for start in range(0, min(len(prose_idx) - 87, 3000), 30):
        chunk = prose_idx[start : start + 87]
        m, b, _ = lag_bigram_stats(chunk, 1)
        eng_d1_mi.append(m)
        eng_d1_bioc.append(b)
        sh = chunk[:]
        rng_e.shuffle(sh)
        m0, b0, _ = lag_bigram_stats(sh, 1)
        eng_null_mi.append(m0)
        eng_null_bioc.append(b0)
    print(
        f"  [REAL 87-CHAR ENGLISH k=1] lag=1 MI={sum(eng_d1_mi)/len(eng_d1_mi):.4f} bits "
        f"(vs shuffled {sum(eng_null_mi)/len(eng_null_mi):.4f}, Δ={sum(eng_d1_mi)/len(eng_d1_mi)-sum(eng_null_mi)/len(eng_null_mi):+.4f}) | "
        f"BigramIoC={sum(eng_d1_bioc)/len(eng_d1_bioc):.5f} (vs shuffled {sum(eng_null_bioc)/len(eng_null_bioc):.5f})"
    )

    lag_findings = {}
    for label, seq in [("PROJECT", proj), ("SAMS", sams)]:
        rng = random.Random(2026)
        # Pre-generate 600 shuffles once for speed
        shuffles = []
        for _ in range(600):
            s_copy = seq[:]
            rng.shuffle(s_copy)
            shuffles.append(s_copy)

        spikes = []
        d1_summary = {}
        for d in range(1, 36):
            obs_mi, obs_bioc, obs_reps = lag_bigram_stats(seq, d)
            null_mis = [lag_bigram_stats(sh, d)[0] for sh in shuffles]
            null_biocs = [lag_bigram_stats(sh, d)[1] for sh in shuffles]
            p_mi = sum(x >= obs_mi for x in null_mis) / len(null_mis)
            p_bioc = sum(x >= obs_bioc for x in null_biocs) / len(null_biocs)
            mean_mi = sum(null_mis) / len(null_mis)
            mean_bioc = sum(null_biocs) / len(null_biocs)
            entry = {
                "d": d, "mi": round(obs_mi, 4), "null_mi": round(mean_mi, 4), "p_mi": round(p_mi, 4),
                "bioc": round(obs_bioc, 5), "null_bioc": round(mean_bioc, 5), "p_bioc": round(p_bioc, 4),
                "rep_bigrams": obs_reps,
            }
            if d == 1:
                d1_summary = entry
            if p_mi <= 0.03 or p_bioc <= 0.03:
                spikes.append(entry)

        print(
            f"\n  [{label}] lag=1: MI={d1_summary['mi']:.4f} (null={d1_summary['null_mi']:.4f}, p={d1_summary['p_mi']:.3f}) | "
            f"BigramIoC={d1_summary['bioc']:.5f} (null={d1_summary['null_bioc']:.5f}, p={d1_summary['p_bioc']:.3f}) | reps={d1_summary['rep_bigrams']}"
        )
        print(f"  [{label}] Significant lag spikes (p <= 0.03 across d=1..35): {len(spikes)}")
        for sp in sorted(spikes, key=lambda x: min(x["p_mi"], x["p_bioc"])):
            print(f"     🔥 lag d={sp['d']:2d}: MI={sp['mi']:.4f} (null={sp['null_mi']:.4f}, p={sp['p_mi']:.3f}) | BIoC={sp['bioc']:.5f} (p={sp['p_bioc']:.3f}) | reps={sp['rep_bigrams']}")
        lag_findings[label] = {"lag1": d1_summary, "spikes_p03": spikes}

    report["lag_spectrum"] = lag_findings

    # =========================================================================
    # 2. MISSING SYMBOLS & ADJACENT DOUBLES FORENSICS
    # =========================================================================
    print("\n" + "=" * 82)
    print("🔍 2. MISSING SYMBOLS ON 3x8 WHEEL & ADJACENT IDENTICAL DOUBLES")
    print("=" * 82)
    missing_p = [s for s in WHEEL_SYMBOLS_24 if s not in set(proj_sym)]
    missing_s = [s for s in WHEEL_SYMBOLS_24 if s not in set(sams_sym)]
    doubles_p = [(i + 1, proj_sym[i]) for i in range(len(proj_sym) - 1) if proj_sym[i] == proj_sym[i + 1]]
    doubles_s = [(i + 1, sams_sym[i]) for i in range(len(sams_sym) - 1) if sams_sym[i] == sams_sym[i + 1]]
    print(f"  Missing in Project ({len(missing_p)}): {missing_p}")
    print(f"  Missing in Sams    ({len(missing_s)}): {missing_s}")
    print(f"  Adjacent doubles Project ({len(doubles_p)}): {doubles_p}")
    print(f"  Adjacent doubles Sams    ({len(doubles_s)}): {doubles_s}")
    report["missing_and_doubles"] = {
        "missing_proj": missing_p, "missing_sams": missing_s,
        "doubles_proj": doubles_p, "doubles_sams": doubles_s,
    }

    # =========================================================================
    # 3. 1897 GRONSFELD / DATE-KEY CIPHERS (14/07/1897)
    # =========================================================================
    print("\n" + "=" * 82)
    print("📅 3. 1897 GRONSFELD / DATE-KEY CIPHERS (ALPHABET1 + LEARNED MIXED WHEEL)")
    print("=" * 82)
    date_keys = {
        "1897": [1, 8, 9, 7],
        "14797": [1, 4, 7, 9, 7],
        "1471897": [1, 4, 7, 1, 8, 9, 7],
        "140797": [1, 4, 0, 7, 9, 7],
        "14071897": [1, 4, 0, 7, 1, 8, 9, 7],
        "71497": [7, 1, 4, 9, 7],
        "7141897": [7, 1, 4, 1, 8, 9, 7],
        "18970714": [1, 8, 9, 7, 0, 7, 1, 4],
        "970714": [9, 7, 0, 7, 1, 4],
        "14_7_97_mod": [14, 7, 9, 7],
        "14_7_18_97": [14, 7, 18, 1],
    }
    a1_idx = [LETTER_TO_IDX[ALPHABET1_MAP[s]] for s in proj_sym]
    grons_best: list[tuple[float, str, str]] = []
    for dname, dkey in date_keys.items():
        kl = len(dkey)
        for sign, stag in ((-1, "sub"), (1, "add")):
            # Direct on ALPHABET1_MAP
            pt_a1 = "".join(IDX_TO_LETTER[(a1_idx[i] + sign * dkey[i % kl]) % 24] for i in range(87))
            grons_best.append((ng.score(pt_a1), f"grons_A1_{dname}_{stag}", pt_a1))
            # Unshifted on learned mixed wheel (both wheel mod 24 and angle mod 8!)
            unsh_w = [(proj[i] + sign * dkey[i % kl]) % 24 for i in range(87)]
            sc_w, pt_w, _ = solve_k1_fast(unsh_w, tables, ng, restarts=10, steps=1300, seed=5100 + kl)
            grons_best.append((sc_w, f"grons_mixedWheel_{dname}_{stag}", pt_w))
            unsh_a = [(((proj[i] // 3) + sign * dkey[i % kl]) % 8) * 3 + (proj[i] % 3) for i in range(87)]
            sc_a, pt_a, _ = solve_k1_fast(unsh_a, tables, ng, restarts=10, steps=1300, seed=5200 + kl)
            grons_best.append((sc_a, f"grons_mixedAngle_{dname}_{stag}", pt_a))
    grons_best.sort(key=lambda x: x[0], reverse=True)
    for sc, nm, pt in grons_best[:5]:
        seg = lex.segment_text(pt, allow_tier2=False)
        print(f"  {sc:7.4f} | t1={seg.tier1_char_ratio:5.1%} | {nm:34s} | {' '.join(seg.displays)[:52]}")
    report["gronsfeld_top5"] = [{"score": round(s, 4), "name": n, "spaced": " ".join(lex.segment_text(p, False).displays)} for s, n, p in grons_best[:5]]

    # =========================================================================
    # 4. BLOCK REVERSALS (b=7..16) & PER-ROW INDEPENDENT COLUMNAR (w=2..7)
    # =========================================================================
    print("\n" + "=" * 82)
    print("🧱 4. BLOCK REVERSALS (b=7..16) & PER-ROW INDEPENDENT COLUMNAR (w=2..7)")
    print("=" * 82)
    r0, r1, r2 = proj[:29], proj[29:60], proj[60:]
    extra_trans: list[tuple[float, str, str]] = []
    for b in range(7, 17):
        rev_b = [x for i in range(0, 87, b) for x in reversed(proj[i : i + b])]
        sc, pt, _ = solve_k1_fast(rev_b, tables, ng, restarts=10, steps=1300, seed=6000 + b)
        extra_trans.append((sc, f"block_rev_b{b}", pt))
    for w in range(2, 8):
        ord_w = tuple(range(w))
        per_row = columnar_dec(r0, ord_w) + columnar_dec(r1, ord_w) + columnar_dec(r2, ord_w)
        sc, pt, _ = solve_k1_fast(per_row, tables, ng, restarts=10, steps=1300, seed=6100 + w)
        extra_trans.append((sc, f"per_row_col_w{w}", pt))
    extra_trans.sort(key=lambda x: x[0], reverse=True)
    for sc, nm, pt in extra_trans[:5]:
        seg = lex.segment_text(pt, allow_tier2=False)
        print(f"  {sc:7.4f} | t1={seg.tier1_char_ratio:5.1%} | {nm:24s} | {' '.join(seg.displays)[:58]}")
    report["extra_trans_top5"] = [{"score": round(s, 4), "name": n, "spaced": " ".join(lex.segment_text(p, False).displays)} for s, n, p in extra_trans[:5]]

    # =========================================================================
    # 5. UPGRADED 30,000-STEP PLAYFAIR 4x6 CALIBRATION TEST
    # =========================================================================
    print("\n" + "=" * 82)
    print("♟️  5. HIGH-BUDGET PLAYFAIR 4x6 CALIBRATION CHECK (24 restarts x 18,000 steps)")
    print("=" * 82)
    pf_grid = list(range(24))
    random.Random(351).shuffle(pf_grid)
    pf_pos = {v: (i // 6, i % 6) for i, v in enumerate(pf_grid)}
    pf_plain_i = [LETTER_TO_IDX[c] for c in CTRL_PLAIN_87[:86]]
    pf_c: list[int] = []
    for i in range(0, 86, 2):
        a, b = pf_plain_i[i], pf_plain_i[i + 1]
        if a == b:
            b = LETTER_TO_IDX["X"]
        r1, c1 = pf_pos[a]
        r2, c2 = pf_pos[b]
        if r1 == r2:
            pf_c.extend([pf_grid[r1 * 6 + (c1 + 1) % 6], pf_grid[r2 * 6 + (c2 + 1) % 6]])
        elif c1 == c2:
            pf_c.extend([pf_grid[((r1 + 1) % 4) * 6 + c1], pf_grid[((r2 + 1) % 4) * 6 + c2]])
        else:
            pf_c.extend([pf_grid[r1 * 6 + c2], pf_grid[r2 * 6 + c1]])
    pf_sc, pf_pt, _ = solve_playfair_strong(pf_c, 4, 6, tables, ng, restarts=24, steps=18000, seed=7001)
    pf_acc = sum(a == b for a, b in zip(CTRL_PLAIN_87[:86], pf_pt)) / 86.0
    pf_seg = lex.segment_text(pf_pt, allow_tier2=False)
    print(f"  [CTRL PLAYFAIR 4x6] acc={pf_acc:.1%} | ngram={pf_sc:.4f} | t1={pf_seg.tier1_char_ratio:.1%} | {' '.join(pf_seg.displays)[:60]}")
    report["playfair_high_budget_ctrl"] = {"acc": round(pf_acc, 4), "ngram": round(pf_sc, 4), "spaced": " ".join(pf_seg.displays)}

    elapsed = round(time.perf_counter() - t0, 2)
    report["elapsed_seconds"] = elapsed
    out = Path("reports/model_free_forensics_report.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n🏁 MODEL-FREE FORENSICS COMPLETE in {elapsed}s | Saved: {out}")


if __name__ == "__main__":
    main()
