#!/usr/bin/env python3
"""Calibrated Deep Cryptanalytic Sweep — Options 1 & 2 (Direct English, 1 Symbol = 1 Letter).

Built on top of the verified 98.8%-accurate v2 Hierarchical Backoff N-gram +
Shotgun SA + Deterministic Pairwise Hill-Climbing engine.

Tests TWO focused, historically grounded families without leaving direct English:
  OPTION 1 — Transposition + 1-to-1 Monoalphabetic Substitution (k=1):
    Tests ~50 geometric reading orders / transpositions across both the project
    and published Sams/Schmeh transcriptions (columnar enc/dec w=2..14, rail
    fence 2..5, vertical 3-row readings, boustrophedon, row permutations,
    block reversals, pair swaps, spirals). Includes a live unseen synthetic
    transposition control (w=7) to prove the sweep detects a hidden transposition.

  OPTION 2 — Hand-Crafted Non-Periodic & Geometric Alphabet Shifts:
    2A. Per-row compass angle rotations (all 64 (d2, d3) shifts of 45° on R2/R3,
        IoC-ranked + top peaks solved in full).
    2B. Per-row 24-symbol wheel shifts (all 576 (s2, s3) cyclic wheel turns on
        R2/R3, IoC-ranked + top peaks solved in full).
    2C. Progressive per-position compass/loop/wheel rotations (step=1..23,
        IoC-ranked + top peaks solved in full).
    2D. Autokey (plaintext & ciphertext) + Progressive Trithemius over Elgar's
        ALPHABET1_MAP (exact exhaustive check over all 24 primers).
    2E. Split-alphabet at the manuscript R3 dot (pos 1..65 vs 66..87),
        1 alphabet per row (R1/R2/R3), and block-alternating 2 alphabets —
        explicitly benchmarked against a SHUFFLED-DORABELLA NULL CONTROL so
        overfitting is exposed immediately.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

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
    PUBLISHED_STANDARD_ROWS,
    HypothesisSpec,
    UnifiedHypothesisSolver,
)

DIR_TO_IDX = {d: i for i, d in enumerate(DIRECTIONS)}
# Natural wheel order of the 24 compass symbols (same order as Elgar's ALPHABET1_MAP!)
WHEEL_SYMBOLS_24 = [f"{loops}{d}" for d in DIRECTIONS for loops in (1, 2, 3)]
WHEEL_TO_IDX = {s: i for i, s in enumerate(WHEEL_SYMBOLS_24)}


def index_of_coincidence(seq: list[str]) -> float:
    n = len(seq)
    if n < 2:
        return 0.0
    counts = Counter(seq)
    return sum(c * (c - 1) for c in counts.values()) / (n * (n - 1))


def split_symbol(sym: str) -> tuple[int, int]:
    """Return (loops 1..3, dir_idx 0..7)."""
    loops = int(sym[0])
    d_idx = DIR_TO_IDX[sym[1:]]
    return loops, d_idx


def make_symbol(loops: int, d_idx: int) -> str:
    return f"{loops}{DIRECTIONS[d_idx % 8]}"


# ---------------------------------------------------------------------------
# Transposition primitives (exact encrypt / decrypt inverses)
# ---------------------------------------------------------------------------

def columnar_enc(seq: list[str], w: int) -> list[str]:
    """Write row-by-row in width w, read column-by-column."""
    n = len(seq)
    return [seq[i] for c in range(w) for i in range(c, n, w)]


def columnar_dec(seq: list[str], w: int) -> list[str]:
    """Exact inverse of columnar_enc(plaintext, w)."""
    n = len(seq)
    full_rows, rem = divmod(n, w)
    cols: list[list[str]] = []
    pos = 0
    for c in range(w):
        h = full_rows + (1 if c < rem else 0)
        cols.append(seq[pos : pos + h])
        pos += h
    out: list[str] = []
    for r in range(full_rows + 1):
        for c in range(w):
            if r < len(cols[c]):
                out.append(cols[c][r])
    return out


def rail_fence_dec(seq: list[str], rails: int) -> list[str]:
    """Exact inverse of rail-fence cipher with `rails` rails."""
    n = len(seq)
    if rails <= 1 or rails >= n:
        return list(seq)
    cycle = 2 * (rails - 1)
    rail_of = []
    for i in range(n):
        m = i % cycle
        rail_of.append(m if m < rails else cycle - m)
    counts = Counter(rail_of)
    chunks: list[list[str]] = []
    pos = 0
    for r in range(rails):
        c = counts[r]
        chunks.append(seq[pos : pos + c])
        pos += c
    ptrs = [0] * rails
    out: list[str] = []
    for r in rail_of:
        out.append(chunks[r][ptrs[r]])
        ptrs[r] += 1
    return out


def block_reverse(seq: list[str], size: int) -> list[str]:
    out: list[str] = []
    for i in range(0, len(seq), size):
        out.extend(reversed(seq[i : i + size]))
    return out


def vertical_3rows(rows: list[list[str]], *, zigzag: bool = False, rtl: bool = False) -> list[str]:
    max_c = max(len(r) for r in rows)
    col_range = range(max_c - 1, -1, -1) if rtl else range(max_c)
    out: list[str] = []
    for step_idx, c in enumerate(col_range):
        row_order = (2, 1, 0) if (zigzag and step_idx % 2 == 1) else (0, 1, 2)
        for r in row_order:
            if c < len(rows[r]):
                out.append(rows[r][c])
    return out


def build_transpositions(rows: list[list[str]], prefix: str, full: bool = True) -> list[tuple[str, list[str]]]:
    r0, r1, r2 = rows
    flat = r0 + r1 + r2
    items: list[tuple[str, list[str]]] = [
        (f"{prefix}_direct", flat),
        (f"{prefix}_reversed_all", list(reversed(flat))),
        (f"{prefix}_each_row_reversed", list(reversed(r0)) + list(reversed(r1)) + list(reversed(r2))),
        (f"{prefix}_rows_bottom_up", r2 + r1 + r0),
        (f"{prefix}_rows_bottom_up_rev", list(reversed(r2)) + list(reversed(r1)) + list(reversed(r0))),
        (f"{prefix}_boustro_R2rev", r0 + list(reversed(r1)) + r2),
        (f"{prefix}_boustro_R1R3rev", list(reversed(r0)) + r1 + list(reversed(r2))),
        (f"{prefix}_vertical_3rows_ltr", vertical_3rows(rows, zigzag=False, rtl=False)),
        (f"{prefix}_vertical_3rows_zig", vertical_3rows(rows, zigzag=True, rtl=False)),
        (f"{prefix}_vertical_3rows_rtl", vertical_3rows(rows, zigzag=False, rtl=True)),
        (f"{prefix}_spiral_R1_R3rev_R2", r0 + list(reversed(r2)) + r1),
        (f"{prefix}_spiral_R1_R3rev_R2rev", r0 + list(reversed(r2)) + list(reversed(r1))),
    ]
    if full:
        items.append((f"{prefix}_pair_swap", block_reverse(flat, 2)))
        for b in (3, 4, 5, 6, 8):
            items.append((f"{prefix}_block_rev_{b}", block_reverse(flat, b)))
        for rails in (2, 3, 4, 5):
            items.append((f"{prefix}_rail_fence_{rails}", rail_fence_dec(flat, rails)))
        for w in range(2, 15):
            items.append((f"{prefix}_col_dec_w{w}", columnar_dec(flat, w)))
        for w in (3, 4, 5, 6, 7, 8, 9, 10, 11, 12):
            items.append((f"{prefix}_col_enc_w{w}", columnar_enc(flat, w)))
    else:
        for rails in (2, 3, 4):
            items.append((f"{prefix}_rail_fence_{rails}", rail_fence_dec(flat, rails)))
        for w in (3, 4, 5, 6, 7, 8, 9, 10, 11):
            items.append((f"{prefix}_col_dec_w{w}", columnar_dec(flat, w)))
            items.append((f"{prefix}_col_enc_w{w}", columnar_enc(flat, w)))
    return items


# ---------------------------------------------------------------------------
# Fast custom-partition solver wrapper (reuses exact calibrated v2 engine!)
# ---------------------------------------------------------------------------

def solve_sequence_with_partitions(
    name: str,
    seq: list[str],
    group_ids: list[int],
    ngram_model: CalibratedEnglishNgramModel,
    lexicon: LexiconEngine,
    *,
    restarts: int = 16,
    steps: int = 1800,
    seed: int = 1897,
) -> dict[str, Any]:
    """Solve any 1-to-1 symbol sequence partitioned into `num_groups` independent alphabets.

    For standard k=1 monoalphabetic: group_ids = [0]*87.
    For 1-alphabet-per-row: group_ids = [0]*29 + [1]*31 + [2]*27.
    For split-at-R3-dot: group_ids = [0]*65 + [1]*22.
    """
    num_groups = max(group_ids) + 1
    # Encode (group_id, symbol) as distinct composite symbols inside a k=1 solver ONLY when
    # groups are independent? No — each group must have its own 24-letter bijection!
    # Our UnifiedHypothesisSolver uses `i % k` for alphabet index; to support ARBITRARY
    # group_ids cleanly without modifying UnifiedHypothesisSolver, we subclass its `_render`
    # and symbol lists right here!
    offline_llm = LLMClient(LLMConfig(provider="none"))
    spec = HypothesisSpec(name=name, period=num_groups, row_wrap=True)

    class PartitionedSolver(UnifiedHypothesisSolver):
        def __init__(self) -> None:
            self.spec = spec
            self.ngram = ngram_model
            self.lexicon = lexicon
            self.llm = offline_llm
            self.seq = list(seq)
            self.group_ids = list(group_ids)
            self.masks = [None] * len(seq)
            self.n = len(seq)
            self.k = num_groups
            self.alpha_syms = [
                sorted({seq[i] for i in range(self.n) if group_ids[i] == g})
                for g in range(num_groups)
            ]
            self.locked_syms = [dict() for _ in range(num_groups)]

        def _render(self, maps: list[dict[str, str]]) -> str:
            gids = self.group_ids
            s = self.seq
            return "".join(maps[gids[i]][s[i]] for i in range(self.n))

        def _init_maps(self, rng: random.Random, use_freq_hint: bool) -> list[dict[str, str]]:
            from dorabella_agents.unified_arena import ENG_FREQ_ORDER

            maps: list[dict[str, str]] = []
            for g in range(self.k):
                m = dict(self.locked_syms[g])
                used = set(m.values())
                free_letters = [ch for ch in ENG_FREQ_ORDER if ch not in used]
                unlocked_syms = [s for s in self.alpha_syms[g] if s not in m]
                if use_freq_hint:
                    counts = Counter(
                        self.seq[i]
                        for i in range(self.n)
                        if self.group_ids[i] == g and self.seq[i] not in m
                    )
                    unlocked_syms.sort(key=lambda s: (-counts[s], rng.random()))
                    pool = free_letters[:]
                    for _ in range(min(5, len(pool))):
                        if len(pool) >= 2:
                            idx = rng.randrange(0, min(len(pool) - 1, 12))
                            pool[idx], pool[idx + 1] = pool[idx + 1], pool[idx]
                    for s, ch in zip(unlocked_syms, pool):
                        m[s] = ch
                else:
                    pool = free_letters[:]
                    rng.shuffle(pool)
                    for s, ch in zip(unlocked_syms, pool):
                        m[s] = ch
                maps.append(m)
            return maps

    solver = PartitionedSolver()
    cand = solver.run(restarts=restarts, steps=steps, ollama_symbols=0, seed=seed)
    return {
        "name": name,
        "groups": num_groups,
        "ioc": round(index_of_coincidence(seq), 5),
        "ngram_score": cand.ngram_score,
        "lex_score": cand.lex_score,
        "tier1_ratio": cand.tier1_ratio,
        "unknown_chars": cand.unknown_chars,
        "spaced": cand.spaced,
        "plaintext": cand.plaintext,
    }


# ---------------------------------------------------------------------------
# Option 2D: Exact Autokey + Progressive Trithemius sweep over ALPHABET1_MAP
# ---------------------------------------------------------------------------

def run_autokey_and_progressive_sweep(
    flat_syms: list[str],
    ngram_model: CalibratedEnglishNgramModel,
    lexicon: LexiconEngine,
) -> list[dict[str, Any]]:
    a1_stream = [ALPHABET1_MAP[s] for s in flat_syms]
    c_to_i = {ch: i for i, ch in enumerate(CANONICAL_LETTERS)}
    c_nums = [c_to_i[ch] for ch in a1_stream]
    n = len(c_nums)
    results: list[dict[str, Any]] = []

    def eval_plain(label: str, nums: list[int]) -> None:
        txt = "".join(CANONICAL_LETTERS[x % 24] for x in nums)
        ng = round(ngram_model.score(txt), 4)
        results.append({"name": label, "ngram_score": ng, "plaintext": txt})

    # 1. Progressive Trithemius: P_i = (C_i - (offset + step * i)) % 24 and Beaufort variant
    for step in range(1, 24):
        for offset in range(24):
            eval_plain(f"prog_sub_step{step}_off{offset}", [(c_nums[i] - (offset + step * i)) % 24 for i in range(n)])
            eval_plain(f"prog_beau_step{step}_off{offset}", [((offset + step * i) - c_nums[i]) % 24 for i in range(n)])

    # 2. Autokey (plaintext-feedback & ciphertext-feedback, additive & subtractive) for all 24 primers
    for primer in range(24):
        p_ch = CANONICAL_LETTERS[primer]
        # Ciphertext autokey: P_i = (C_i - C_{i-1}) % 24
        p_csub = [(c_nums[0] - primer) % 24] + [(c_nums[i] - c_nums[i - 1]) % 24 for i in range(1, n)]
        eval_plain(f"autokey_cipher_sub_{p_ch}", p_csub)
        p_cadd = [(c_nums[0] + primer) % 24] + [(c_nums[i] + c_nums[i - 1]) % 24 for i in range(1, n)]
        eval_plain(f"autokey_cipher_add_{p_ch}", p_cadd)
        p_cbeau = [(primer - c_nums[0]) % 24] + [(c_nums[i - 1] - c_nums[i]) % 24 for i in range(1, n)]
        eval_plain(f"autokey_cipher_beau_{p_ch}", p_cbeau)

        # Plaintext autokey: P_i = (C_i - P_{i-1}) % 24
        p_psub = [(c_nums[0] - primer) % 24]
        for i in range(1, n):
            p_psub.append((c_nums[i] - p_psub[-1]) % 24)
        eval_plain(f"autokey_plain_sub_{p_ch}", p_psub)

        # Plaintext autokey Beaufort: P_i = (P_{i-1} - C_i) % 24
        p_pbeau = [(primer - c_nums[0]) % 24]
        for i in range(1, n):
            p_pbeau.append((p_pbeau[-1] - c_nums[i]) % 24)
        eval_plain(f"autokey_plain_beau_{p_ch}", p_pbeau)

    results.sort(key=lambda r: r["ngram_score"], reverse=True)
    top = results[:5]
    for item in top:
        seg = lexicon.segment_text(item["plaintext"], allow_tier2=False)
        item["spaced"] = " ".join(seg.displays)
        item["tier1_ratio"] = round(seg.tier1_char_ratio, 4)
        item["unknown_chars"] = seg.unknown_chars
    return top


# ---------------------------------------------------------------------------
# Main sweep runner
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Options 1 & 2 Calibrated Cryptanalytic Sweep (Direct English).")
    parser.add_argument("--restarts", type=int, default=16, help="SA + Hill-Climb restarts per candidate.")
    parser.add_argument("--steps", type=int, default=1800, help="SA steps per restart.")
    parser.add_argument("--llm-judge", action="store_true", help="Optionally invoke Ollama on top 3 finalists.")
    parser.add_argument("--report", default="reports/options12_sweep_report.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    ngram_model = get_ngram_model()
    lexicon = get_default_lexicon()

    proj_rows = [[normalize_symbol(tok.split("/")[0]) for tok in row] for row in ROW_SYMBOLS]
    proj_flat = [s for row in proj_rows for s in row]
    sams_rows = [list(r) for r in PUBLISHED_STANDARD_ROWS]

    # =========================================================================
    # STEP 0: SYNTHETIC TRANSPOSITION CONTROL (proves Option 1 detects it!)
    # =========================================================================
    print("=" * 82)
    print("🧪 STEP 0: SYNTHETIC TRANSPOSITION CONTROL (k=1 + Columnar w=7 — NOT Dorabella)")
    print("=" * 82)
    ctrl_plain = canonicalize_text(
        "DEAR FRIEND DO YOU REMEMBER THE QUIET WALK WE TOOK BY THE RIVER BEFORE DINNER LAST SUNDAY EVENING IN JULY"
    )[:87]
    rng_ctrl = random.Random(777)
    perm = list(CANONICAL_LETTERS)
    rng_ctrl.shuffle(perm)
    enc = dict(zip(CANONICAL_LETTERS, perm))
    ctrl_cipher = columnar_enc([enc[ch] for ch in ctrl_plain], 7)
    # Test the exact decryptor columnar_dec(..., 7) vs wrong columnar_dec(..., 5)
    ctrl_hit = solve_sequence_with_partitions(
        "CTRL_col_dec_w7", columnar_dec(ctrl_cipher, 7), [0] * 87, ngram_model, lexicon,
        restarts=args.restarts, steps=args.steps, seed=101,
    )
    ctrl_miss = solve_sequence_with_partitions(
        "CTRL_wrong_w5", columnar_dec(ctrl_cipher, 5), [0] * 87, ngram_model, lexicon,
        restarts=args.restarts, steps=args.steps, seed=102,
    )
    ctrl_acc = sum(a == b for a, b in zip(ctrl_plain, ctrl_hit["plaintext"])) / 87.0
    print(f"  Original:       {ctrl_plain}")
    print(f"  RIGHT trans w7: acc={ctrl_acc:.1%} | ngram={ctrl_hit['ngram_score']} | tier1={ctrl_hit['tier1_ratio']:.1%} | unk={ctrl_hit['unknown_chars']}")
    print(f"                  {ctrl_hit['spaced']}")
    print(f"  WRONG trans w5: ngram={ctrl_miss['ngram_score']} | tier1={ctrl_miss['tier1_ratio']:.1%} | unk={ctrl_miss['unknown_chars']} (noise baseline)")

    # =========================================================================
    # OPTION 1: MASSIVE TRANSPOSITION + k=1 MONOALPHABETIC SWEEP
    # =========================================================================
    print("\n" + "=" * 82)
    print("🧭 OPTION 1: TRANSPOSITION + 1-TO-1 SUBSTITUTION SWEEP (Project + Sams/Schmeh)")
    print("=" * 82)
    trans_list = build_transpositions(proj_rows, "proj", full=True) + build_transpositions(sams_rows, "sams", full=False)
    print(f"Testing {len(trans_list)} geometric transpositions with calibrated {args.restarts}x{args.steps} solver...")

    opt1_results: list[dict[str, Any]] = []
    for idx, (t_name, t_seq) in enumerate(trans_list, start=1):
        res = solve_sequence_with_partitions(
            t_name, t_seq, [0] * len(t_seq), ngram_model, lexicon,
            restarts=args.restarts, steps=args.steps, seed=1900 + idx * 17,
        )
        opt1_results.append(res)
        if res["ngram_score"] > -2.65 or idx % 15 == 0 or idx == len(trans_list):
            flag = "🔥 BREAKTHROUGH?!" if res["ngram_score"] > -2.50 else "  "
            print(
                f"  [{idx:2d}/{len(trans_list)}] {flag} {t_name:28s} | ngram={res['ngram_score']:7.4f} "
                f"| tier1={res['tier1_ratio']:5.1%} | unk={res['unknown_chars']:2d} | {res['spaced'][:55]}"
            )

    opt1_results.sort(key=lambda r: (r["ngram_score"], r["tier1_ratio"]), reverse=True)
    print("\n  --- TOP 8 OPTION 1 TRANSPOSITIONS (Reference real English ~ -2.23, unk=0) ---")
    for rank, r in enumerate(opt1_results[:8], start=1):
        print(
            f"  #{rank} {r['name']:28s} | ngram={r['ngram_score']:7.4f} | tier1={r['tier1_ratio']:5.1%} "
            f"| unk={r['unknown_chars']:2d} | {r['spaced'][:68]}"
        )

    # =========================================================================
    # OPTION 2A & 2B: PER-ROW COMPASS ANGLE & 24-WHEEL ROTATIONS (IoC PRE-FILTER)
    # =========================================================================
    print("\n" + "=" * 82)
    print("🎡 OPTION 2A/2B: PER-ROW GEOMETRIC WHEEL/ANGLE ROTATIONS (Zero-Overfit k=1)")
    print("=" * 82)
    base_ioc = index_of_coincidence(proj_flat)
    print(f"  Baseline Dorabella IoC (no rotation): {base_ioc:.5f} (English ~ 0.0680)")

    # 2A: All 64 (d2, d3) compass-angle rotations on R2 & R3 (preserving loop count!)
    angle_cands: list[tuple[float, str, list[str]]] = []
    for d2 in range(8):
        for d3 in range(8):
            if d2 == 0 and d3 == 0:
                continue
            r0_s = proj_rows[0]
            r1_s = [make_symbol(l, d + d2) for l, d in (split_symbol(s) for s in proj_rows[1])]
            r2_s = [make_symbol(l, d + d3) for l, d in (split_symbol(s) for s in proj_rows[2])]
            seq = r0_s + r1_s + r2_s
            angle_cands.append((index_of_coincidence(seq), f"row_angle_d2={d2*45}_d3={d3*45}", seq))
    angle_cands.sort(key=lambda x: x[0], reverse=True)
    print("  Top 6 per-row 45° angle rotations by IoC:")
    for ioc_v, lbl, _ in angle_cands[:6]:
        print(f"    {lbl:28s} -> IoC = {ioc_v:.5f}")

    # 2B: All 576 (s2, s3) cyclic 24-wheel rotations on R2 & R3
    wheel_cands: list[tuple[float, str, list[str]]] = []
    for s2 in range(24):
        for s3 in range(24):
            if s2 == 0 and s3 == 0:
                continue
            r0_s = proj_rows[0]
            r1_s = [WHEEL_SYMBOLS_24[(WHEEL_TO_IDX[s] + s2) % 24] for s in proj_rows[1]]
            r2_s = [WHEEL_SYMBOLS_24[(WHEEL_TO_IDX[s] + s3) % 24] for s in proj_rows[2]]
            seq = r0_s + r1_s + r2_s
            wheel_cands.append((index_of_coincidence(seq), f"row_wheel_s2={s2}_s3={s3}", seq))
    wheel_cands.sort(key=lambda x: x[0], reverse=True)
    print("  Top 6 per-row 24-wheel turns by IoC:")
    for ioc_v, lbl, _ in wheel_cands[:6]:
        print(f"    {lbl:28s} -> IoC = {ioc_v:.5f}")

    # 2C: Progressive per-position angle/loop/wheel rotations
    prog_geom_cands: list[tuple[float, str, list[str]]] = []
    for step in range(1, 8):
        seq = [make_symbol(split_symbol(s)[0], split_symbol(s)[1] - step * i) for i, s in enumerate(proj_flat)]
        prog_geom_cands.append((index_of_coincidence(seq), f"prog_angle_step{step}", seq))
    for step in range(1, 3):
        seq = [make_symbol(((split_symbol(s)[0] - 1 - step * i) % 3) + 1, split_symbol(s)[1]) for i, s in enumerate(proj_flat)]
        prog_geom_cands.append((index_of_coincidence(seq), f"prog_loops_step{step}", seq))
    for step in range(1, 24):
        seq = [WHEEL_SYMBOLS_24[(WHEEL_TO_IDX[s] - step * i) % 24] for i, s in enumerate(proj_flat)]
        prog_geom_cands.append((index_of_coincidence(seq), f"prog_wheel_step{step}", seq))
    prog_geom_cands.sort(key=lambda x: x[0], reverse=True)
    print("  Top 5 progressive per-position geometric rotations by IoC:")
    for ioc_v, lbl, _ in prog_geom_cands[:5]:
        print(f"    {lbl:28s} -> IoC = {ioc_v:.5f}")

    # Solve the top IoC peaks from 2A, 2B, 2C with full 98.8% solver!
    opt2_geom_pool = angle_cands[:6] + wheel_cands[:6] + prog_geom_cands[:5]
    opt2_geom_results: list[dict[str, Any]] = []
    print(f"\n  Running full calibrated solver on top {len(opt2_geom_pool)} geometric-shift IoC peaks...")
    for idx, (_ioc_v, lbl, seq) in enumerate(opt2_geom_pool, start=1):
        res = solve_sequence_with_partitions(
            lbl, seq, [0] * len(seq), ngram_model, lexicon,
            restarts=args.restarts, steps=args.steps, seed=2500 + idx * 19,
        )
        opt2_geom_results.append(res)
        print(
            f"    [{idx:2d}/{len(opt2_geom_pool)}] {lbl:28s} | IoC={res['ioc']:.5f} | ngram={res['ngram_score']:7.4f} "
            f"| tier1={res['tier1_ratio']:5.1%} | unk={res['unknown_chars']:2d} | {res['spaced'][:50]}"
        )
    opt2_geom_results.sort(key=lambda r: (r["ngram_score"], r["tier1_ratio"]), reverse=True)

    # =========================================================================
    # OPTION 2D: EXACT AUTOKEY & PROGRESSIVE TRITHEMIUS ON ALPHABET1_MAP
    # =========================================================================
    print("\n" + "=" * 82)
    print("🔑 OPTION 2D: EXHAUSTIVE AUTOKEY & PROGRESSIVE SWEEP OVER ELGAR ALPHABET1_MAP")
    print("=" * 82)
    opt2d_top = run_autokey_and_progressive_sweep(proj_flat, ngram_model, lexicon)
    for r in opt2d_top:
        print(
            f"  {r['name']:28s} | ngram={r['ngram_score']:7.4f} | tier1={r['tier1_ratio']:5.1%} "
            f"| unk={r['unknown_chars']:2d} | {r['spaced'][:58]}"
        )

    # =========================================================================
    # OPTION 2E: NON-PERIODIC MULTI-ALPHABET SPLITS + SHUFFLED NULL CONTROL!
    # =========================================================================
    print("\n" + "=" * 82)
    print("🧩 OPTION 2E: NON-PERIODIC SPLITS (PER-ROW, R3-DOT, BLOCKS) vs RANDOM NULL CONTROL")
    print("=" * 82)
    # Build a random shuffled copy of Dorabella's exact 87 symbols to measure overfitting baseline!
    rng_null = random.Random(4242)
    null_seq = proj_flat[:]
    rng_null.shuffle(null_seq)

    split_specs: list[tuple[str, list[str], list[int]]] = [
        ("split_R3_dot_pos65 (2 alphas)", proj_flat, [0] * 65 + [1] * 22),
        ("NULL_CONTROL_split65", null_seq, [0] * 65 + [1] * 22),
        ("split_halves_44_43 (2 alphas)", proj_flat, [0] * 44 + [1] * 43),
        ("block_alt_2_AABB (2 alphas)", proj_flat, [(i // 2) % 2 for i in range(87)]),
        ("block_alt_3_AAABBB (2 alphas)", proj_flat, [(i // 3) % 2 for i in range(87)]),
        ("block_alt_4_AAAABBBB (2 alphas)", proj_flat, [(i // 4) % 2 for i in range(87)]),
        ("per_row_3_alphabets (R1/R2/R3)", proj_flat, [0] * 29 + [1] * 31 + [2] * 27),
        ("NULL_CONTROL_per_row_3", null_seq, [0] * 29 + [1] * 31 + [2] * 27),
    ]
    opt2e_results: list[dict[str, Any]] = []
    for idx, (s_name, s_seq, g_ids) in enumerate(split_specs, start=1):
        res = solve_sequence_with_partitions(
            s_name, s_seq, g_ids, ngram_model, lexicon,
            restarts=max(args.restarts, 18), steps=args.steps, seed=3100 + idx * 23,
        )
        opt2e_results.append(res)
        tag = "⚪ NULL" if "NULL_CONTROL" in s_name else "🔹 TEST"
        print(
            f"  {tag} {s_name:32s} | ngram={res['ngram_score']:7.4f} | tier1={res['tier1_ratio']:5.1%} "
            f"| unk={res['unknown_chars']:2d} | {res['spaced'][:52]}"
        )

    elapsed = round(time.perf_counter() - t0, 2)
    print("\n" + "=" * 82)
    print(f"🏁 SWEEP COMPLETE in {elapsed}s — BEST OVERALL NON-OVERFITTING (k=1) CANDIDATES:")
    print("=" * 82)
    all_k1 = sorted(opt1_results + opt2_geom_results, key=lambda r: (r["ngram_score"], r["tier1_ratio"]), reverse=True)
    for rank, r in enumerate(all_k1[:6], start=1):
        print(
            f"  #{rank} {r['name']:28s} | ngram={r['ngram_score']:7.4f} | tier1={r['tier1_ratio']:5.1%} "
            f"| unk={r['unknown_chars']:2d}"
        )
        print(f"     {r['spaced']}")

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "synthetic_transposition_control": {
            "original": ctrl_plain,
            "accuracy_w7": round(ctrl_acc, 4),
            "right_w7": ctrl_hit,
            "wrong_w5": ctrl_miss,
        },
        "option1_transpositions_top15": opt1_results[:15],
        "option2_geometric_shifts": opt2_geom_results,
        "option2d_autokey_progressive_top5": opt2d_top,
        "option2e_nonperiodic_splits_vs_null": opt2e_results,
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n✅ Full report saved to: {report_path}")


if __name__ == "__main__":
    main()
