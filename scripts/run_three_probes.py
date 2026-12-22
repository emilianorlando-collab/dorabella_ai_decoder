#!/usr/bin/env python3
"""Three Targeted Cryptanalytic Probes on Dorabella (Direct English, 1 Symbol = 1 Letter).

1. PROBE 1 — ±45° Angular Transcription Noise Sensitivity Curve:
   Tests how much ±45° symbol-reading noise (0%, 5%, 10%, 15%, 20%, 25%) is
   needed to collapse a genuine 87-char k=1 English cipher down to Dorabella's
   observed k=1 floor (-2.88), plus a Loops x Directions independence Chi-Square.

2. PROBE 2 — Digraphic / Playfair (4x6 & 3x8) Fingerprint + Live Solver:
   - Model-free digraphic statistics (invariant to any symbol mapping): aligned
     double-symbol collisions, Digraphic IoC (offset 0 vs offset 1), reversed
     pair symmetry (AB vs BA).
   - Live calibrated 4x6 Playfair synthetic control + Dorabella 4x6 & 3x8
     Playfair attacks over Elgar's ALPHABET1_MAP (offsets 0 & 1).

3. PROBE 3 — Exhaustive Keyed Columnar Transposition + k=1 Substitution:
   - Live synthetic w=5 keyed columnar control (keyword='ELGAR') to verify the
     fast 2-stage funnel detects the hidden column permutation cleanly.
   - Exhaustive sweep over ALL 4! = 24 permutations (w=4), ALL 5! = 120
     permutations (w=5), plus 28 historical Elgar keywords (w=6..10) on BOTH
     project and Sams/Schmeh transcriptions, followed by deep polish of top 10.
"""

from __future__ import annotations

import itertools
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
    ALPHABET1_MAP,
    CANONICAL_LETTERS,
    DIRECTIONS,
    ROW_SYMBOLS,
    canonicalize_text,
)
from dorabella_agents.lexicon_engine import LexiconEngine, get_default_lexicon
from dorabella_agents.llm_client import LLMClient, LLMConfig
from dorabella_agents.ngram_model import CalibratedEnglishNgramModel, get_ngram_model
from dorabella_agents.unified_arena import (
    ENG_FREQ_ORDER,
    PUBLISHED_STANDARD_ROWS,
    HypothesisSpec,
    UnifiedHypothesisSolver,
)

DIR_TO_IDX = {d: i for i, d in enumerate(DIRECTIONS)}
WHEEL_SYMBOLS_24 = [f"{loops}{d}" for d in DIRECTIONS for loops in (1, 2, 3)]


def split_symbol(sym: str) -> tuple[int, int]:
    return int(sym[0]), DIR_TO_IDX[sym[1:]]


def make_symbol(loops: int, d_idx: int) -> str:
    return f"{loops}{DIRECTIONS[d_idx % 8]}"


# ---------------------------------------------------------------------------
# Fast k=1 solver helper (reuses exact calibrated v2 engine)
# ---------------------------------------------------------------------------

def solve_k1(
    name: str,
    seq: list[str],
    ngram_model: CalibratedEnglishNgramModel,
    lexicon: LexiconEngine,
    *,
    restarts: int = 12,
    steps: int = 1600,
    seed: int = 1897,
    hybrid_polish: bool = True,
) -> dict[str, Any]:
    offline_llm = LLMClient(LLMConfig(provider="none"))
    spec = HypothesisSpec(name=name, period=1, row_wrap=True)
    solver = UnifiedHypothesisSolver(spec, ngram_model, lexicon, offline_llm)
    solver.seq = list(seq)
    solver.n = len(seq)
    solver.masks = [None] * solver.n
    solver.alpha_syms = [sorted(set(seq))]
    solver.locked_syms = [{}]

    if hybrid_polish:
        cand = solver.run(restarts=restarts, steps=steps, ollama_symbols=0, seed=seed)
        return {
            "name": name,
            "ngram_score": cand.ngram_score,
            "lex_score": cand.lex_score,
            "tier1_ratio": cand.tier1_ratio,
            "unknown_chars": cand.unknown_chars,
            "spaced": cand.spaced,
            "plaintext": cand.plaintext,
        }

    # Ultra-fast Stage-1-only n-gram screen (for sweeping 170+ permutations quickly)
    rng = random.Random(seed)
    best_e = -1e12
    best_maps: list[dict[str, str]] | None = None
    for r in range(restarts):
        maps = solver._init_maps(rng, use_freq_hint=(r % 2 == 0))
        cur_e = ngram_model.score_total(solver._render(maps))
        unlocked = solver.alpha_syms[0]
        for step in range(steps):
            frac = 1.0 - step / max(steps, 1)
            temp = max(0.08, 4.0 * (frac ** 1.8))
            amap = maps[0]
            s1 = rng.choice(unlocked)
            old_ch = amap[s1]
            used = set(amap.values())
            free = [ch for ch in ENG_FREQ_ORDER if ch not in used]
            if free and (len(unlocked) < 2 or rng.random() < 0.18):
                amap[s1] = free[rng.randrange(max(1, min(len(free), 8)))]
                s2 = None
            else:
                s2 = rng.choice([s for s in unlocked if s != s1])
                amap[s1], amap[s2] = amap[s2], amap[s1]
            nxt_e = ngram_model.score_total(solver._render(maps))
            delta = nxt_e - cur_e
            if delta > 0 or rng.random() < math.exp(delta / temp):
                cur_e = nxt_e
            else:
                if s2 is None:
                    amap[s1] = old_ch
                else:
                    amap[s1], amap[s2] = amap[s2], amap[s1]
        hc_e, maps = solver._deterministic_hill_climb(maps, rng, use_hybrid=False, max_passes=8)
        if hc_e > best_e:
            best_e = hc_e
            best_maps = maps

    assert best_maps is not None
    txt = solver._render(best_maps)
    ng = round(ngram_model.score(txt), 4)
    return {
        "name": name,
        "ngram_score": ng,
        "plaintext": txt,
    }


# ---------------------------------------------------------------------------
# PROBE 1: ±45° Angular Transcription Noise Sensitivity + Loops x Dir Chi-Sq
# ---------------------------------------------------------------------------

def run_probe_1(
    proj_flat: list[str],
    ngram_model: CalibratedEnglishNgramModel,
    lexicon: LexiconEngine,
) -> dict[str, Any]:
    print("=" * 82)
    print("🔬 PROBE 1 — ±45° TRANSCRIPTION NOISE SENSITIVITY & LOOPS × ANGLE INDEPENDENCE")
    print("=" * 82)

    # 1A: Contingency Chi-Square of loops (1,2,3) vs directions (8) on Dorabella
    loop_counts = Counter()
    dir_counts = Counter()
    cell_counts = Counter()
    for s in proj_flat:
        l, d = split_symbol(s)
        loop_counts[l] += 1
        dir_counts[d] += 1
        cell_counts[(l, d)] += 1
    n = len(proj_flat)
    chi2 = 0.0
    for l in (1, 2, 3):
        for d in range(8):
            exp = (loop_counts[l] * dir_counts[d]) / n
            if exp > 0:
                chi2 += ((cell_counts[(l, d)] - exp) ** 2) / exp
    print(f"  Dorabella Loop counts (1/2/3): {dict(sorted(loop_counts.items()))}")
    print(f"  Dorabella Dir counts (0..7):   { {DIRECTIONS[d]: dir_counts[d] for d in range(8)} }")
    print(f"  Loops × Directions Chi-Square (df=14): chi2 = {chi2:.2f} (random expected ~14.0, p<0.01 threshold ~29.1)")

    # 1B: Noise sensitivity curve on an unseen 87-char true k=1 English cipher
    plain = canonicalize_text(
        "MY DEAR FRIEND DO YOU REMEMBER THE QUIET WALK WE TOOK BY THE RIVER BEFORE DINNER LAST SUNDAY EVENING IN JULY"
    )[:87]
    rng = random.Random(2026)
    syms_perm = WHEEL_SYMBOLS_24[:]
    rng.shuffle(syms_perm)
    enc = dict(zip(CANONICAL_LETTERS, syms_perm))
    clean_cipher = [enc[ch] for ch in plain]

    curve: list[dict[str, Any]] = []
    print("\n  Corrupting a TRUE 87-char k=1 English cipher with ±45° eye-reading errors:")
    for noise_pct in (0, 5, 10, 15, 20, 25):
        rng_n = random.Random(500 + noise_pct)
        noisy = list(clean_cipher)
        k_err = round(87 * noise_pct / 100.0)
        err_positions = rng_n.sample(range(87), k_err) if k_err > 0 else []
        for pos in err_positions:
            l, d = split_symbol(noisy[pos])
            step = rng_n.choice((-1, 1))
            noisy[pos] = make_symbol(l, d + step)
        res = solve_k1(
            f"noise_{noise_pct}pct", noisy, ngram_model, lexicon,
            restarts=18, steps=2000, seed=600 + noise_pct, hybrid_polish=True,
        )
        acc = sum(a == b for a, b in zip(plain, res["plaintext"])) / 87.0
        entry = {
            "noise_pct": noise_pct,
            "corrupted_symbols": k_err,
            "char_accuracy": round(acc, 4),
            "ngram_score": res["ngram_score"],
            "tier1_ratio": res["tier1_ratio"],
            "unknown_chars": res["unknown_chars"],
            "spaced": res["spaced"],
        }
        curve.append(entry)
        print(
            f"    ±45° noise={noise_pct:2d}% ({k_err:2d}/87 errs) -> acc={acc:5.1%} | ngram={res['ngram_score']:7.4f} "
            f"| tier1={res['tier1_ratio']:5.1%} | unk={res['unknown_chars']:2d} | {res['spaced'][:48]}"
        )
    print("    (Reference: Dorabella k=1 direct gave ngram=-2.8881 / -2.8971, unk=27..38)")
    return {"loops_dir_chi2_df14": round(chi2, 2), "noise_curve": curve}


# ---------------------------------------------------------------------------
# PROBE 2: Digraphic / Playfair (4x6 & 3x8) Fingerprint + Live Solver
# ---------------------------------------------------------------------------

def digraphic_stats(seq: list[str], label: str) -> dict[str, Any]:
    out: dict[str, Any] = {"label": label}
    for offset in (0, 1):
        pairs = [(seq[i], seq[i + 1]) for i in range(offset, len(seq) - 1, 2)]
        np = len(pairs)
        doubles = sum(1 for a, b in pairs if a == b)
        counts = Counter(pairs)
        dioc = sum(c * (c - 1) for c in counts.values()) / max(np * (np - 1), 1)
        rev_hits = sum(1 for (a, b) in counts if a != b and (b, a) in counts) // 2
        out[f"offset_{offset}"] = {
            "num_pairs": np,
            "same_symbol_doubles": doubles,
            "digraphic_ioc": round(dioc, 5),
            "reversed_pair_types": rev_hits,
            "top_pairs": [[f"{a}-{b}", c] for (a, b), c in counts.most_common(4) if c > 1],
        }
    return out


def playfair_encrypt_24(plain: str, grid: list[str], rows: int, cols: int) -> str:
    pos = {ch: (i // cols, i % cols) for i, ch in enumerate(grid)}
    # Clean plaintext pairs (replace second char of double with X if aligned)
    pairs: list[tuple[str, str]] = []
    i = 0
    while i < len(plain):
        a = plain[i]
        b = plain[i + 1] if i + 1 < len(plain) else "X"
        if a == b:
            b = "X" if a != "X" else "Z"
        pairs.append((a, b))
        i += 2
    out: list[str] = []
    for a, b in pairs:
        r1, c1 = pos[a]
        r2, c2 = pos[b]
        if r1 == r2:
            out.append(grid[r1 * cols + (c1 + 1) % cols])
            out.append(grid[r2 * cols + (c2 + 1) % cols])
        elif c1 == c2:
            out.append(grid[((r1 + 1) % rows) * cols + c1])
            out.append(grid[((r2 + 1) % rows) * cols + c2])
        else:
            out.append(grid[r1 * cols + c2])
            out.append(grid[r2 * cols + c1])
    return "".join(out)


def playfair_decrypt_24(cipher: str, grid: list[str], rows: int, cols: int) -> str:
    pos = {ch: (i // cols, i % cols) for i, ch in enumerate(grid)}
    out: list[str] = []
    for i in range(0, len(cipher) - 1, 2):
        a, b = cipher[i], cipher[i + 1]
        if a == b:
            out.append(a)
            out.append(b)
            continue
        r1, c1 = pos[a]
        r2, c2 = pos[b]
        if r1 == r2:
            out.append(grid[r1 * cols + (c1 - 1) % cols])
            out.append(grid[r2 * cols + (c2 - 1) % cols])
        elif c1 == c2:
            out.append(grid[((r1 - 1) % rows) * cols + c1])
            out.append(grid[((r2 - 1) % rows) * cols + c2])
        else:
            out.append(grid[r1 * cols + c2])
            out.append(grid[r2 * cols + c1])
    return "".join(out)


def solve_playfair_24(
    cipher: str,
    rows: int,
    cols: int,
    ngram_model: CalibratedEnglishNgramModel,
    lexicon: LexiconEngine,
    *,
    restarts: int = 12,
    steps: int = 4000,
    seed: int = 88,
) -> dict[str, Any]:
    rng = random.Random(seed)
    best_e = -1e12
    best_grid: list[str] = list(CANONICAL_LETTERS)

    for r in range(restarts):
        grid = list(CANONICAL_LETTERS)
        rng.shuffle(grid)
        cur_e = ngram_model.score_total(playfair_decrypt_24(cipher, grid, rows, cols))
        for step in range(steps):
            frac = 1.0 - step / steps
            temp = max(0.08, 4.5 * (frac ** 1.7))
            move_type = rng.random()
            if move_type < 0.82:
                i, j = rng.sample(range(24), 2)
                grid[i], grid[j] = grid[j], grid[i]
                nxt_e = ngram_model.score_total(playfair_decrypt_24(cipher, grid, rows, cols))
                if nxt_e > cur_e or rng.random() < math.exp((nxt_e - cur_e) / temp):
                    cur_e = nxt_e
                else:
                    grid[i], grid[j] = grid[j], grid[i]
            elif move_type < 0.91:
                # Swap two rows
                r1, r2 = rng.sample(range(rows), 2)
                cand = grid[:]
                for c in range(cols):
                    cand[r1 * cols + c], cand[r2 * cols + c] = cand[r2 * cols + c], cand[r1 * cols + c]
                nxt_e = ngram_model.score_total(playfair_decrypt_24(cipher, cand, rows, cols))
                if nxt_e > cur_e or rng.random() < math.exp((nxt_e - cur_e) / temp):
                    grid = cand
                    cur_e = nxt_e
            else:
                # Swap two cols
                c1, c2 = rng.sample(range(cols), 2)
                cand = grid[:]
                for rr in range(rows):
                    cand[rr * cols + c1], cand[rr * cols + c2] = cand[rr * cols + c2], cand[rr * cols + c1]
                nxt_e = ngram_model.score_total(playfair_decrypt_24(cipher, cand, rows, cols))
                if nxt_e > cur_e or rng.random() < math.exp((nxt_e - cur_e) / temp):
                    grid = cand
                    cur_e = nxt_e

        # Pairwise hill-climb finish
        for _ in range(5):
            imp = False
            for i in range(24):
                for j in range(i + 1, 24):
                    grid[i], grid[j] = grid[j], grid[i]
                    nxt_e = ngram_model.score_total(playfair_decrypt_24(cipher, grid, rows, cols))
                    if nxt_e > cur_e + 1e-6:
                        cur_e = nxt_e
                        imp = True
                    else:
                        grid[i], grid[j] = grid[j], grid[i]
            if not imp:
                break

        if cur_e > best_e:
            best_e = cur_e
            best_grid = grid[:]

    pt = playfair_decrypt_24(cipher, best_grid, rows, cols)
    seg = lexicon.segment_text(pt, allow_tier2=False)
    return {
        "shape": f"{rows}x{cols}",
        "ngram_score": round(ngram_model.score(pt), 4),
        "tier1_ratio": round(seg.tier1_char_ratio, 4),
        "unknown_chars": seg.unknown_chars,
        "spaced": " ".join(seg.displays),
        "plaintext": pt,
    }


def run_probe_2(
    proj_flat: list[str],
    sams_flat: list[str],
    ngram_model: CalibratedEnglishNgramModel,
    lexicon: LexiconEngine,
) -> dict[str, Any]:
    print("\n" + "=" * 82)
    print("♟️  PROBE 2 — DIGRAPHIC / PLAYFAIR (4×6 & 3×8) FINGERPRINT + LIVE SOLVER")
    print("=" * 82)

    st_proj = digraphic_stats(proj_flat, "project_87")
    st_sams = digraphic_stats(sams_flat, "sams_schmeh_87")
    for st in (st_proj, st_sams):
        print(f"  [{st['label']}] (Random Digraphic IoC ~ 0.00174 | Standard Playfair has 0 aligned doubles!)")
        for off in ("offset_0", "offset_1"):
            d = st[off]
            print(
                f"    {off}: pairs={d['num_pairs']} | aligned_doubles={d['same_symbol_doubles']} "
                f"| DIoC={d['digraphic_ioc']:.5f} | rev_AB_BA={d['reversed_pair_types']} | top={d['top_pairs']}"
            )

    # Synthetic 86-char 4x6 Playfair control
    pf_plain = canonicalize_text(
        "MY DEAR SISTER PLEASE TELL ME IF YOU CAN MEET US BY THE STATION BEFORE SEVEN THIS FRIDAY EVENING AT HOME SOON"
    )[:86]
    rng = random.Random(1897)
    key_grid = list(CANONICAL_LETTERS)
    rng.shuffle(key_grid)
    pf_cipher = playfair_encrypt_24(pf_plain, key_grid, 4, 6)
    pf_ctrl = solve_playfair_24(pf_cipher, 4, 6, ngram_model, lexicon, restarts=10, steps=3500, seed=11)
    pf_acc = sum(a == b for a, b in zip(pf_plain, pf_ctrl["plaintext"])) / len(pf_plain)
    print(f"\n  [SYNTHETIC 4x6 PLAYFAIR CONTROL — 86 chars]")
    print(f"    Recovered: acc={pf_acc:.1%} | ngram={pf_ctrl['ngram_score']} | tier1={pf_ctrl['tier1_ratio']:.1%} | unk={pf_ctrl['unknown_chars']}")
    print(f"               {pf_ctrl['spaced'][:95]}")

    # Dorabella over ALPHABET1_MAP (offsets 0 & 1, shapes 4x6 and 3x8)
    a1_str = "".join(ALPHABET1_MAP[s] for s in proj_flat)
    dorabella_pf: list[dict[str, Any]] = []
    print("\n  [DORABELLA PLAYFAIR ATTACK OVER ALPHABET1_MAP]")
    for rows, cols in ((4, 6), (3, 8)):
        for off in (0, 1):
            sub = a1_str[off : off + 86]
            res = solve_playfair_24(sub, rows, cols, ngram_model, lexicon, restarts=10, steps=3500, seed=200 + rows * 10 + off)
            res["offset"] = off
            dorabella_pf.append(res)
            print(
                f"    Playfair {rows}x{cols} (off={off}) -> ngram={res['ngram_score']:7.4f} "
                f"| tier1={res['tier1_ratio']:5.1%} | unk={res['unknown_chars']:2d} | {res['spaced'][:56]}"
            )
    return {
        "digraphic_stats": {"project": st_proj, "sams_schmeh": st_sams},
        "synthetic_4x6_control": {"accuracy": round(pf_acc, 4), **pf_ctrl},
        "dorabella_playfair": dorabella_pf,
    }


# ---------------------------------------------------------------------------
# PROBE 3: Exhaustive Keyed Columnar Transposition (w=4, w=5, & Elgar Keywords)
# ---------------------------------------------------------------------------

def keyword_to_order(word: str) -> tuple[int, ...]:
    """Standard alphabetical column reading order for a keyword (e.g. ELGAR -> (3, 0, 2, 1, 4))."""
    indexed = sorted(enumerate(word.upper()), key=lambda x: (x[1], x[0]))
    return tuple(i for i, _ch in indexed)


def keyed_columnar_enc(seq: list[str], order: tuple[int, ...]) -> list[str]:
    w = len(order)
    n = len(seq)
    cols = [[seq[i] for i in range(c, n, w)] for c in range(w)]
    out: list[str] = []
    for c in order:
        out.extend(cols[c])
    return out


def keyed_columnar_dec(seq: list[str], order: tuple[int, ...]) -> list[str]:
    w = len(order)
    n = len(seq)
    full_rows, rem = divmod(n, w)
    cols: list[list[str]] = [[] for _ in range(w)]
    pos = 0
    for c in order:
        h = full_rows + (1 if c < rem else 0)
        cols[c] = seq[pos : pos + h]
        pos += h
    out: list[str] = []
    for r in range(full_rows + 1):
        for c in range(w):
            if r < len(cols[c]):
                out.append(cols[c][r])
    return out


HISTORICAL_KEYWORDS = [
    "ELGAR", "EDWARD", "PENNY", "DORA", "BELLA", "DORABELLA", "ALICE", "MARCO",
    "MUSIC", "MALVERN", "WORCESTER", "ENIGMA", "CIPHER", "SECRET", "FRIEND",
    "LETTER", "LONDON", "CARICE", "JULY", "SUMMER", "MELODY", "VIOLIN",
    "FORLI", "BICYCLE", "GARDEN", "HARMONY", "RIDDLE", "PUZZLE",
]


def run_probe_3(
    proj_flat: list[str],
    sams_flat: list[str],
    ngram_model: CalibratedEnglishNgramModel,
    lexicon: LexiconEngine,
) -> dict[str, Any]:
    print("\n" + "=" * 82)
    print("🗝️  PROBE 3 — KEYED COLUMNAR TRANSPOSITION (ALL w=4, ALL w=5, & 28 ELGAR KEYWORDS)")
    print("=" * 82)

    # 3A: Synthetic w=5 Keyed Columnar Control (keyword = ELGAR)
    ctrl_plain = canonicalize_text(
        "DEAR FRIEND DO YOU REMEMBER THE QUIET WALK WE TOOK BY THE RIVER BEFORE DINNER LAST SUNDAY EVENING IN JULY THIS YEAR"
    )[:87]
    rng = random.Random(303)
    perm = list(CANONICAL_LETTERS)
    rng.shuffle(perm)
    enc = dict(zip(CANONICAL_LETTERS, perm))
    true_order = keyword_to_order("ELGAR")
    ctrl_cipher = keyed_columnar_enc([enc[ch] for ch in ctrl_plain], true_order)

    # Verify our fast screen (6 restarts x 1000 steps) easily separates ELGAR from wrong orders!
    c_right = solve_k1("CTRL_ELGAR", keyed_columnar_dec(ctrl_cipher, true_order), ngram_model, lexicon, restarts=6, steps=1000, seed=1, hybrid_polish=False)
    c_wrong = solve_k1("CTRL_WRONG", keyed_columnar_dec(ctrl_cipher, (0, 1, 2, 3, 4)), ngram_model, lexicon, restarts=6, steps=1000, seed=2, hybrid_polish=False)
    c_right_full = solve_k1("CTRL_ELGAR_FULL", keyed_columnar_dec(ctrl_cipher, true_order), ngram_model, lexicon, restarts=16, steps=1800, seed=3, hybrid_polish=True)
    c_acc = sum(a == b for a, b in zip(ctrl_plain, c_right_full["plaintext"])) / 87.0
    print(f"  [SYNTHETIC w=5 KEYWORD='ELGAR' CONTROL]")
    print(f"    Fast screen RIGHT order {true_order}: ngram={c_right['ngram_score']}  vs  WRONG order (0,1,2,3,4): ngram={c_wrong['ngram_score']}")
    print(f"    Full polish RIGHT order: acc={c_acc:.1%} | tier1={c_right_full['tier1_ratio']:.1%} | {c_right_full['spaced'][:78]}")

    # 3B: Build candidate list: ALL 24 w=4 + ALL 120 w=5 (project) + 28 keywords (project & sams)
    jobs: list[tuple[str, list[str]]] = []
    for p in itertools.permutations(range(4)):
        jobs.append((f"proj_w4_{''.join(map(str, p))}", keyed_columnar_dec(proj_flat, p)))
    for p in itertools.permutations(range(5)):
        jobs.append((f"proj_w5_{''.join(map(str, p))}", keyed_columnar_dec(proj_flat, p)))
    seen_kw: set[tuple[str, tuple[int, ...]]] = set()
    for kw in HISTORICAL_KEYWORDS:
        if len(kw) >= 6:
            ord_k = keyword_to_order(kw)
            if ("proj", ord_k) not in seen_kw:
                seen_kw.add(("proj", ord_k))
                jobs.append((f"proj_kw_{kw}", keyed_columnar_dec(proj_flat, ord_k)))
            if ("sams", ord_k) not in seen_kw:
                seen_kw.add(("sams", ord_k))
                jobs.append((f"sams_kw_{kw}", keyed_columnar_dec(sams_flat, ord_k)))
        else:
            ord_k = keyword_to_order(kw)
            if ("sams", ord_k) not in seen_kw:
                seen_kw.add(("sams", ord_k))
                jobs.append((f"sams_kw_{kw}", keyed_columnar_dec(sams_flat, ord_k)))

    print(f"\n  Stage A: Fast calibrated screening of {len(jobs)} keyed columnar permutations...")
    screened: list[tuple[float, str, list[str]]] = []
    for idx, (jname, jseq) in enumerate(jobs, start=1):
        res = solve_k1(jname, jseq, ngram_model, lexicon, restarts=6, steps=1000, seed=4000 + idx, hybrid_polish=False)
        screened.append((res["ngram_score"], jname, jseq))
        if res["ngram_score"] > -2.65 or idx % 45 == 0 or idx == len(jobs):
            flag = "🔥 SPIKE!" if res["ngram_score"] > -2.55 else "  "
            print(f"    [{idx:3d}/{len(jobs)}] {flag} {jname:22s} | screen_ngram={res['ngram_score']:7.4f}")

    screened.sort(key=lambda x: x[0], reverse=True)
    print("\n  Stage B: Deep calibrated polish (20x2000 + Tier-1 words) on Top 10 finalists...")
    finalists: list[dict[str, Any]] = []
    for rank, (_sc, jname, jseq) in enumerate(screened[:10], start=1):
        res = solve_k1(jname, jseq, ngram_model, lexicon, restarts=20, steps=2000, seed=5000 + rank, hybrid_polish=True)
        finalists.append(res)
        print(
            f"    #{rank:2d} {jname:22s} | ngram={res['ngram_score']:7.4f} | tier1={res['tier1_ratio']:5.1%} "
            f"| unk={res['unknown_chars']:2d} | {res['spaced'][:58]}"
        )
    finalists.sort(key=lambda r: (r["ngram_score"], r["tier1_ratio"]), reverse=True)
    return {
        "synthetic_elgar_w5_control": {
            "screen_right_ngram": c_right["ngram_score"],
            "screen_wrong_ngram": c_wrong["ngram_score"],
            "full_accuracy": round(c_acc, 4),
            "full_spaced": c_right_full["spaced"],
        },
        "total_permutations_screened": len(jobs),
        "top_10_finalists": finalists,
    }


def main() -> None:
    t0 = time.perf_counter()
    ngram_model = get_ngram_model()
    lexicon = get_default_lexicon()

    proj_rows = [[normalize_symbol(tok.split("/")[0]) for tok in row] for row in ROW_SYMBOLS]
    proj_flat = [s for row in proj_rows for s in row]
    sams_flat = [ch for row in PUBLISHED_STANDARD_ROWS for ch in row]

    p1 = run_probe_1(proj_flat, ngram_model, lexicon)
    p2 = run_probe_2(proj_flat, sams_flat, ngram_model, lexicon)
    p3 = run_probe_3(proj_flat, sams_flat, ngram_model, lexicon)

    elapsed = round(time.perf_counter() - t0, 2)
    print("\n" + "=" * 82)
    print(f"🏁 ALL 3 PROBES COMPLETE in {elapsed}s")
    print("=" * 82)

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "probe1_noise_and_chi2": p1,
        "probe2_digraphic_playfair": p2,
        "probe3_keyed_columnar": p3,
    }
    report_path = Path("reports/three_probes_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"✅ Report saved to: {report_path}")


if __name__ == "__main__":
    main()
