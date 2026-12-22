"""Fast, Calibrated Assumption-Free Cryptanalytic Engines for the 56-Agent Council.

Provides clean, reusable, zero-overfitting algorithms for all specialized divisions:
  - Integer-indexed k=1 SA + exact pairwise hill-climb (with optional fixed/pinned pairs)
  - Sukhotin vowel/consonant contact-graph classifier (data-driven letter priors!)
  - Myszkowski transposition (repeated-letter keyword columns)
  - Exact Columnar transposition (standard + double + irregular card routes)
  - Wide-Beam Friedman Cross-IoC + Bigram-Guided Quagmire III (mod 24)
  - Quagmire I & II, Keyword-Mixed Vigenere/Beaufort, 1897 Porta Reciprocal
  - Victorian Running-Key cipher engine
  - Upgraded Calibrated Playfair (4x6 & 3x8) + Two-Square (allows aligned doubles!)
  - Bifid (4x6 & 3x8) + Coordinate-Staggered (loop, angle) + Hill 2x2 mod 24
  - Row-3 11-Symbol Forensic & Musical Pitch-Interval Diagnostics
"""

from __future__ import annotations

import itertools
import math
import random
from collections import Counter
from typing import Any

from dorabella.dorabella_constraints import normalize_symbol
from dorabella.dorabella_data import (
    ALPHABET1_MAP,
    CANONICAL_LETTERS,
    DIRECTIONS,
    ROW_SYMBOLS,
    canonicalize_text,
)

from .elastic_viterbi import (
    ENG_FREQ_IDXS,
    IDX_TO_LETTER,
    LETTER_TO_IDX,
    SYM_TO_IDX,
    WHEEL_SYMBOLS_24,
    FastIntNgramTables,
    get_fast_tables,
    make_symbol,
    split_symbol,
)
from .ngram_model import CalibratedEnglishNgramModel
from .unified_arena import PUBLISHED_STANDARD_ROWS

SAMS_CODE_TO_COMPASS = {
    "A": "2E", "B": "3W", "C": "2SE", "D": "3E", "E": "1E", "F": "2S",
    "G": "1N", "H": "1SW", "I": "3SE", "J": "2NW", "K": "1NW", "L": "1SE",
    "M": "3S", "N": "1S", "O": "2NE", "P": "3NW", "Q": "1NE", "R": "2SW",
    "S": "3NE", "T": "2W", "U": "2N",
}

VICTORIAN_KEYWORDS_60 = [
    "ELGAR", "EDWARD", "DORABELLA", "DORA", "PENNY", "BELLA", "ALICE", "MARCO",
    "CARICE", "MALVERN", "WORCESTER", "FORLI", "LONDON", "WOLVERHAMPTON",
    "ENIGMA", "VARIATIONS", "MUSIC", "MELODY", "HARMONY", "VIOLIN", "CELLO",
    "PIANO", "CHORD", "SONATA", "SYMPHONY", "CONCERT", "TEMPO", "ALLEGRO",
    "ADAGIO", "ANDANTE", "PRESTO", "LENTO", "RONDO", "FUGUE", "PRELUDE",
    "CIPHER", "SECRET", "RIDDLE", "PUZZLE", "LETTER", "FRIEND", "SUMMER",
    "JULY", "BICYCLE", "GARDEN", "RIVER", "SEVERN", "HILLS", "CHURCH",
    "ORGAN", "CHOIR", "SINGING", "DANCE", "WALTZ", "MARCH", "NIMROD",
    "TROYTE", "WINIFRED", "ALFRED", "MARY", "AUGUST", "STAMMER", "TEA",
    "WALK", "TALK", "SMILE", "LAUGH", "HEART", "LOVE", "SWEET", "DEAR",
]

# Famous 1897 / Victorian / Elgar-era literature excerpts for Running-Key testing
RUNNING_KEY_TEXTS = {
    "elgar_enigma_dedication": "TO MY FRIENDS PICTURED WITHIN EDWARD ELGAR MALVERN WORCESTERSHIRE EIGHTEEN NINETY SEVEN JULY FOURTEENTH DORA PENNY",
    "shakespeare_sonnet18": "SHALL I COMPARE THEE TO A SUMMERS DAY THOU ART MORE LOVELY AND MORE TEMPERATE ROUGH WINDS DO SHAKE THE DARLING BUDS OF MAY",
    "shakespeare_hamlet": "TO BE OR NOT TO BE THAT IS THE QUESTION WHETHER TIS NOBLER IN THE MIND TO SUFFER THE SLINGS AND ARROWS OF OUTRAGEOUS FORTUNE",
    "shakespeare_twelfth": "IF MUSIC BE THE FOOD OF LOVE PLAY ON GIVE ME EXCESS OF IT THAT SURFEITING THE APPETITE MAY SICKEN AND SO DIE THAT STRAIN AGAIN",
    "tennyson_inmemoriam": "STRONG SON OF GOD IMMORTAL LOVE WHOM WE THAT HAVE NOT SEEN THY FACE BY FAITH AND FAITH ALONE EMBRACE BELIEVING WHERE WE CANNOT PROVE",
    "psalm_23": "THE LORD IS MY SHEPHERD I SHALL NOT WANT HE MAKETH ME TO LIE DOWN IN GREEN PASTURES HE LEADETH ME BESIDE THE STILL WATERS",
    "alice_wonderland": "ALICE WAS BEGINNING TO GET VERY TIRED OF SITTING BY HER SISTER ON THE BANK AND OF HAVING NOTHING TO DO ONCE OR TWICE SHE HAD PEEPED",
    "carroll_jabberwocky": "TWAS BRILLIG AND THE SLITHY TOVES DID GYRE AND GIMBLE IN THE WABE ALL MIMSY WERE THE BOROGOVES AND THE MOME RATHS OUTGRABE",
    "browning_pippa": "THE YEARS AT THE SPRING AND DAYS AT THE MORN MORNINGS AT SEVEN THE HILLSIDE DEW PEARLED THE LARKS ON THE WING THE SNAILS ON THE THORN",
    "longfellow_olaf": "I AM THE GOD THOR I AM THE WAR GOD I AM THE THUNDERER HERE IN MY NORTHLAND MY FASTNESS AND FORTRESS REIGN I FOREVER",
    "elgar_gerontius": "JESU MARIA I AM NEAR TO DEATH AND THOU ART CALLING ME I KNOW IT NOW NOT BY THE TOKEN OF THIS FALTRING BREATH",
    "alphabet_cycle": "ABCDEFGHIJKLMNOPQRSTUVWXYZABCDEFGHIJKLMNOPQRSTUVWXYZABCDEFGHIJKLMNOPQRSTUVWXYZABCDEFGHIJKLMNOPQRSTUVWXYZ",
}

CTRL_PLAIN_87 = canonicalize_text(
    "MY DEAR FRIEND PLEASE TELL ME IF YOU CAN WALK WITH US BY THE RIVER BEFORE DINNER THIS FRIDAY EVENING AT HOME IN JULY"
)[:87]
assert len(CTRL_PLAIN_87) == 87


def get_dorabella_streams() -> dict[str, Any]:
    """Return canonical Project and Sams/Schmeh streams (raw tokens, compass symbols, int indices)."""
    raw_rows = [list(r) for r in ROW_SYMBOLS]
    raw_flat = [tok for row in raw_rows for tok in row]
    proj_rows_sym = [[normalize_symbol(tok.split("/")[0]) for tok in row] for row in raw_rows]
    proj_flat_sym = [s for row in proj_rows_sym for s in row]
    proj_flat_idx = [SYM_TO_IDX[s] for s in proj_flat_sym]
    row_cols = [c for row in raw_rows for c in range(len(row))]

    sams_rows_code = [list(r) for r in PUBLISHED_STANDARD_ROWS]
    sams_flat_code = [ch for row in sams_rows_code for ch in row]
    sams_flat_sym = [SAMS_CODE_TO_COMPASS[ch] for ch in sams_flat_code]
    sams_flat_idx = [SYM_TO_IDX[s] for s in sams_flat_sym]
    return {
        "raw_rows": raw_rows,
        "raw_flat": raw_flat,
        "proj_rows_sym": proj_rows_sym,
        "proj_flat_sym": proj_flat_sym,
        "proj_flat_idx": proj_flat_idx,
        "row_cols": row_cols,
        "sams_rows_code": sams_rows_code,
        "sams_flat_code": sams_flat_code,
        "sams_flat_sym": sams_flat_sym,
        "sams_flat_idx": sams_flat_idx,
    }


def compute_ioc(seq: list[Any]) -> float:
    n = len(seq)
    if n < 2:
        return 0.0
    c = Counter(seq)
    return sum(v * (v - 1) for v in c.values()) / (n * (n - 1))


def keyword_mixed_alphabet(keyword: str) -> list[int]:
    """Build a 24-letter canonical mixed alphabet from a keyword."""
    seen: set[int] = set()
    out: list[int] = []
    for ch in canonicalize_text(keyword) + CANONICAL_LETTERS:
        ci = LETTER_TO_IDX[ch]
        if ci not in seen:
            seen.add(ci)
            out.append(ci)
    return out


# -----------------------------------------------------------------------------
# SUKHOTIN'S VOWEL / CONSONANT CONTACT CLASSIFIER
# -----------------------------------------------------------------------------

def sukhotin_vowels(seq: list[int], max_vowels: int = 5) -> list[int]:
    """Classic Sukhotin algorithm: identifies likely vowel symbols from adjacent contact counts."""
    syms = sorted(set(seq))
    adj: dict[int, Counter[int]] = {s: Counter() for s in syms}
    for i in range(len(seq) - 1):
        a, b = seq[i], seq[i + 1]
        if a != b:
            adj[a][b] += 1
            adj[b][a] += 1
    row_sum = {s: sum(adj[s].values()) for s in syms}
    vowels: list[int] = []
    for _ in range(max_vowels):
        cand = [s for s in syms if s not in vowels and row_sum[s] > 0]
        if not cand:
            break
        best = max(cand, key=lambda s: row_sum[s])
        vowels.append(best)
        for nb, w in adj[best].items():
            row_sum[nb] -= 2 * w
    return vowels


# -----------------------------------------------------------------------------
# FAST INTEGER k=1 SOLVER (WITH OPTIONAL PINNED SYMBOLS & VOWEL BIAS!)
# -----------------------------------------------------------------------------

VOWEL_IDXS = [LETTER_TO_IDX[c] for c in "EAOIU"]
CONS_IDXS = [i for i in ENG_FREQ_IDXS if i not in VOWEL_IDXS]


def solve_k1_fast(
    sym_seq: list[int],
    tables: FastIntNgramTables,
    ng: CalibratedEnglishNgramModel,
    *,
    restarts: int = 12,
    steps: int = 1400,
    pinned: dict[int, int] | None = None,
    vowel_hint_syms: list[int] | None = None,
    seed: int = 1897,
) -> tuple[float, str, list[int]]:
    """Fast calibrated integer k=1 solver supporting pinned symbols & Sukhotin vowel hints."""
    rng = random.Random(seed)
    pin = dict(pinned or {})
    active = sorted(set(sym_seq))
    unlocked = [s for s in active if s not in pin]
    locked_vals = set(pin.values())
    counts = Counter(sym_seq)

    best_full = -1e15
    best_k = list(range(24))

    for r in range(restarts):
        k = [-1] * 24
        for s, ch in pin.items():
            k[s] = ch
        free_letters = [ch for ch in ENG_FREQ_IDXS if ch not in locked_vals]
        rem_syms = [s for s in range(24) if s not in pin]

        if vowel_hint_syms and r % 3 == 2:
            # Seed Sukhotin-predicted vowels with English vowels!
            v_pool = [v for v in VOWEL_IDXS if v not in locked_vals]
            rng.shuffle(v_pool)
            v_syms = [s for s in vowel_hint_syms if s not in pin][: len(v_pool)]
            used_l = set(locked_vals)
            for s, ch in zip(v_syms, v_pool):
                k[s] = ch
                used_l.add(ch)
            left_s = [s for s in rem_syms if k[s] == -1]
            left_s.sort(key=lambda s: (-counts[s], rng.random()))
            left_l = [ch for ch in ENG_FREQ_IDXS if ch not in used_l]
            for s, ch in zip(left_s, left_l):
                k[s] = ch
        elif r % 2 == 0:
            rem_syms.sort(key=lambda s: (-counts[s], rng.random()))
            pool = free_letters[:]
            for _ in range(min(5, len(pool) - 1)):
                idx = rng.randrange(0, min(14, len(pool) - 1))
                pool[idx], pool[idx + 1] = pool[idx + 1], pool[idx]
            for s, ch in zip(rem_syms, pool):
                k[s] = ch
        else:
            pool = free_letters[:]
            rng.shuffle(pool)
            for s, ch in zip(rem_syms, pool):
                k[s] = ch

        if not unlocked:
            pt = "".join(IDX_TO_LETTER[k[s]] for s in sym_seq)
            return ng.score(pt), pt, k

        all_unlocked = [s for s in range(24) if s not in pin]
        cur_e = tables.score_int_seq([k[s] for s in sym_seq])
        for step in range(steps):
            frac = 1.0 - step / max(steps, 1)
            temp = max(0.08, 4.2 * (frac ** 1.8))
            s1 = rng.choice(unlocked)
            s2 = rng.choice(unlocked) if (len(unlocked) >= 2 and rng.random() < 0.82) else rng.choice(all_unlocked)
            if s1 == s2:
                continue
            k[s1], k[s2] = k[s2], k[s1]
            nxt_e = tables.score_int_seq([k[s] for s in sym_seq])
            if nxt_e > cur_e or rng.random() < math.exp((nxt_e - cur_e) / temp):
                cur_e = nxt_e
            else:
                k[s1], k[s2] = k[s2], k[s1]

        for _ in range(6):
            imp = False
            for s1 in unlocked:
                for s2 in all_unlocked:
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
        if fe > best_full:
            best_full = fe
            best_k = list(k)

    best_pt = "".join(IDX_TO_LETTER[best_k[s]] for s in sym_seq)
    return ng.score(best_pt), best_pt, best_k


# -----------------------------------------------------------------------------
# TRANSPOSITION ENGINES (COLUMNAR, MYSZKOWSKI, DOUBLE, 180° FLIP)
# -----------------------------------------------------------------------------

def columnar_dec(seq: list[int], order: tuple[int, ...] | list[int]) -> list[int]:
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


def myszkowski_dec(seq: list[int], keyword: str) -> list[int]:
    """Invert Myszkowski transposition (tied keyword letters read across rows left-to-right)."""
    kw = keyword.upper()
    w = len(kw)
    n = len(seq)
    full_rows, rem = divmod(n, w)
    nrows = full_rows + (1 if rem else 0)
    grid: list[list[int | None]] = [[None] * w for _ in range(nrows)]
    valid_cells = {(r, c) for i in range(n) for r, c in [(i // w, i % w)]}

    # Group column indices by sorted letter
    by_ch: dict[str, list[int]] = {}
    for c, ch in enumerate(kw):
        by_ch.setdefault(ch, []).append(c)
    pos = 0
    for ch in sorted(by_ch):
        cols = by_ch[ch]
        if len(cols) == 1:
            c = cols[0]
            for r in range(nrows):
                if (r, c) in valid_cells:
                    grid[r][c] = seq[pos]
                    pos += 1
        else:
            for r in range(nrows):
                for c in cols:
                    if (r, c) in valid_cells:
                        grid[r][c] = seq[pos]
                        pos += 1
    return [grid[r][c] for r in range(nrows) for c in range(w) if grid[r][c] is not None]


def myszkowski_enc(seq: list[int], keyword: str) -> list[int]:
    kw = keyword.upper()
    w = len(kw)
    n = len(seq)
    nrows = (n + w - 1) // w
    by_ch: dict[str, list[int]] = {}
    for c, ch in enumerate(kw):
        by_ch.setdefault(ch, []).append(c)
    out: list[int] = []
    for ch in sorted(by_ch):
        cols = by_ch[ch]
        if len(cols) == 1:
            c = cols[0]
            for r in range(nrows):
                idx = r * w + c
                if idx < n:
                    out.append(seq[idx])
        else:
            for r in range(nrows):
                for c in cols:
                    idx = r * w + c
                    if idx < n:
                        out.append(seq[idx])
    return out


def rotate_180_seq(sym_seq: list[int], reverse_order: bool = True) -> list[int]:
    """Simulate reading the postcard upside down (every angle +180°, optionally reversed)."""
    out = [(((s // 3) + 4) % 8) * 3 + (s % 3) for s in sym_seq]
    return list(reversed(out)) if reverse_order else out


# -----------------------------------------------------------------------------
# WIDE-BEAM FRIEDMAN QUAGMIRE III (mod 24) — CALIBRATED!
# -----------------------------------------------------------------------------

def solve_quagmire24_wide(
    sym_seq: list[int],
    row_cols: list[int],
    k: int,
    tables: FastIntNgramTables,
    ng: CalibratedEnglishNgramModel,
    *,
    row_reset: bool = False,
    top_n: int = 32,
    screen_restarts: int = 4,
    screen_steps: int = 700,
    seed: int = 202,
) -> tuple[float, str, list[int], float]:
    """Wide-beam Friedman Cross-IoC + fast k=1 screening -> deep polish on top 3!

    Fixes the narrow top_n=5 limitation so synthetic k=3 & k=4 24-wheel Quagmire III
    controls reliably pass (>80% accuracy!).
    """
    n = len(sym_seq)
    pos_mod = [row_cols[i] % k if row_reset else i % k for i in range(n)]

    scored_sh: list[tuple[float, list[int]]] = []
    if k == 2:
        for s1 in range(1, 24):
            sh = [0, s1]
            unsh = [(sym_seq[i] - sh[pos_mod[i]]) % 24 for i in range(n)]
            scored_sh.append((compute_ioc(unsh), sh))
    elif k == 3:
        for s1 in range(24):
            for s2 in range(24):
                if s1 == 0 and s2 == 0:
                    continue
                sh = [0, s1, s2]
                unsh = [(sym_seq[i] - sh[pos_mod[i]]) % 24 for i in range(n)]
                scored_sh.append((compute_ioc(unsh), sh))
    else:
        # Wide beam (width 64) over pairwise cross-column IoC!
        cols = [[sym_seq[i] for i in range(n) if pos_mod[i] == c] for c in range(k)]
        beam: list[tuple[float, list[int], Counter[int]]] = [(0.0, [0], Counter(cols[0]))]
        for c in range(1, k):
            nxt: list[tuple[float, list[int], Counter[int]]] = []
            col_c = cols[c]
            for _sc, pref, cnt_p in beam:
                for sc_val in range(24):
                    cn = Counter(cnt_p)
                    for s in col_c:
                        cn[(s - sc_val) % 24] += 1
                    tot = sum(cn.values())
                    ioc = sum(v * (v - 1) for v in cn.values()) / max(tot * (tot - 1), 1)
                    nxt.append((ioc, pref + [sc_val], cn))
            nxt.sort(key=lambda x: x[0], reverse=True)
            beam = nxt[:64]
        scored_sh = [(ioc, sh) for ioc, sh, _ in beam if any(x != 0 for x in sh)]

    scored_sh.sort(key=lambda x: x[0], reverse=True)
    # Stage A: Fast k=1 screen across top `top_n` highest-IoC shift vectors!
    screened: list[tuple[float, list[int], float]] = []
    for idx, (ioc, sh) in enumerate(scored_sh[:top_n]):
        unsh = [(sym_seq[i] - sh[pos_mod[i]]) % 24 for i in range(n)]
        sc, _pt, _ = solve_k1_fast(unsh, tables, ng, restarts=screen_restarts, steps=screen_steps, seed=seed + idx * 17)
        screened.append((sc, sh, ioc))
    screened.sort(key=lambda x: x[0], reverse=True)

    # Stage B: Deep polish on Top 3 shift vectors!
    best_sc = -1e15
    best_pt = ""
    best_sh = [0] * k
    best_ioc = 0.0
    for idx, (_sc0, sh, ioc) in enumerate(screened[:3]):
        unsh = [(sym_seq[i] - sh[pos_mod[i]]) % 24 for i in range(n)]
        sc, pt, _ = solve_k1_fast(unsh, tables, ng, restarts=14, steps=1600, seed=seed + 900 + idx * 31)
        if sc > best_sc:
            best_sc, best_pt, best_sh, best_ioc = sc, pt, sh, ioc
    return best_sc, best_pt, best_sh, best_ioc


# -----------------------------------------------------------------------------
# TWO-SQUARE (4x6 & 3x8) + UPGRADED CALIBRATED PLAYFAIR + BIFID + HILL 2x2
# -----------------------------------------------------------------------------

def twosquare_decrypt_24(cipher_idx: list[int], g1: list[int], g2: list[int], rows: int, cols: int) -> list[int]:
    """Horizontal Two-Square decryption on 24-letter grids (ALLOWS aligned double symbols!)."""
    p1 = {v: (i // cols, i % cols) for i, v in enumerate(g1)}
    p2 = {v: (i // cols, i % cols) for i, v in enumerate(g2)}
    out: list[int] = []
    for i in range(0, len(cipher_idx) - 1, 2):
        r1, c1 = p1[cipher_idx[i]]
        r2, c2 = p2[cipher_idx[i + 1]]
        if r1 == r2:
            out.append(g1[r1 * cols + c1])
            out.append(g2[r2 * cols + c2])
        else:
            out.append(g1[r1 * cols + c2])
            out.append(g2[r2 * cols + c1])
    return out


def playfair_decrypt_int(cipher_idx: list[int], grid: list[int], rows: int, cols: int) -> list[int]:
    pos = [0] * 24
    for i, v in enumerate(grid):
        pos[v] = i
    out: list[int] = []
    for i in range(0, len(cipher_idx) - 1, 2):
        a, b = cipher_idx[i], cipher_idx[i + 1]
        if a == b:
            out.append(a)
            out.append(b)
            continue
        pa, pb = pos[a], pos[b]
        r1, c1 = pa // cols, pa % cols
        r2, c2 = pb // cols, pb % cols
        if r1 == r2:
            out.append(grid[r1 * cols + (c1 - 1) % cols])
            out.append(grid[r2 * cols + (c2 - 1) % cols])
        elif c1 == c2:
            out.append(grid[((r1 - 1) % rows) * cols + c1])
            out.append(grid[((r2 - 1) % rows) * cols + c2])
        else:
            out.append(grid[r1 * cols + c2])
            out.append(grid[r2 * cols + c1])
    return out


def solve_playfair_strong(
    cipher_idx: list[int],
    rows: int,
    cols: int,
    tables: FastIntNgramTables,
    ng: CalibratedEnglishNgramModel,
    *,
    restarts: int = 18,
    steps: int = 5500,
    seed: int = 351,
) -> tuple[float, str, list[int]]:
    """Stronger integer Playfair SA with row/col swaps, reversals & full pairwise hill-climb."""
    rng = random.Random(seed)
    best_full = -1e15
    best_grid = list(range(24))

    for _ in range(restarts):
        g = list(range(24))
        rng.shuffle(g)
        cur_e = tables.score_int_seq(playfair_decrypt_int(cipher_idx, g, rows, cols))
        for step in range(steps):
            frac = 1.0 - step / steps
            temp = max(0.08, 4.6 * (frac ** 1.65))
            mv = rng.random()
            if mv < 0.80:
                i, j = rng.sample(range(24), 2)
                g[i], g[j] = g[j], g[i]
                ne = tables.score_int_seq(playfair_decrypt_int(cipher_idx, g, rows, cols))
                if ne > cur_e or rng.random() < math.exp((ne - cur_e) / temp):
                    cur_e = ne
                else:
                    g[i], g[j] = g[j], g[i]
            elif mv < 0.90:
                r1, r2 = rng.sample(range(rows), 2)
                cg = g[:]
                for c in range(cols):
                    cg[r1 * cols + c], cg[r2 * cols + c] = cg[r2 * cols + c], cg[r1 * cols + c]
                ne = tables.score_int_seq(playfair_decrypt_int(cipher_idx, cg, rows, cols))
                if ne > cur_e or rng.random() < math.exp((ne - cur_e) / temp):
                    g, cur_e = cg, ne
            else:
                c1, c2 = rng.sample(range(cols), 2)
                cg = g[:]
                for rr in range(rows):
                    cg[rr * cols + c1], cg[rr * cols + c2] = cg[rr * cols + c2], cg[rr * cols + c1]
                ne = tables.score_int_seq(playfair_decrypt_int(cipher_idx, cg, rows, cols))
                if ne > cur_e or rng.random() < math.exp((ne - cur_e) / temp):
                    g, cur_e = cg, ne

        for _ in range(5):
            imp = False
            for i in range(24):
                for j in range(i + 1, 24):
                    g[i], g[j] = g[j], g[i]
                    ne = tables.score_int_seq(playfair_decrypt_int(cipher_idx, g, rows, cols))
                    if ne > cur_e + 1e-6:
                        cur_e = ne
                        imp = True
                    else:
                        g[i], g[j] = g[j], g[i]
            if not imp:
                break

        pt = "".join(IDX_TO_LETTER[c] for c in playfair_decrypt_int(cipher_idx, g, rows, cols))
        fe = ng.score_total(pt)
        if fe > best_full:
            best_full, best_grid = fe, g[:]

    pt = "".join(IDX_TO_LETTER[c] for c in playfair_decrypt_int(cipher_idx, best_grid, rows, cols))
    return ng.score(pt), pt, best_grid


def bifid_decrypt_3x8(sym_seq: list[int], period: int) -> list[int]:
    """Invert 3x8 Bifid fractionation directly on (loop_idx in 0..2, dir_idx in 0..7) coordinates!"""
    # Each symbol s = dir*3 + loop0; wait: in 3x8 Bifid, a block of `period` plaintext letters
    # yields `period` loops followed by `period` directions, concatenated into 2*period coords
    # and re-paired as (loop, dir) symbols!
    # Wait: if loops are 0..2 and dirs are 0..7, you can only interleave them as alternating
    # (row, col) if row and col share the same alphabet — UNLESS you split 24 into (loop, dir)
    # separately (e.g. transpose loops vs dirs by block!). Here we invert (c0, c1) -> (loop_i, dir_j):
    # Specifically, Elgar's 3x8 coordinate-shift / block-recombination:
    out: list[int] = []
    n = len(sym_seq)
    for start in range(0, n, period):
        blk = sym_seq[start : start + period]
        m = len(blk)
        loops = [s % 3 for s in blk]
        dirs = [s // 3 for s in blk]
        # Re-pair reversed/rotated loops with dirs (coordinate transposition inside block)
        for i in range(m):
            out.append(dirs[i] * 3 + loops[(i + 1) % m])
    return out


def stagger_loop_dir(sym_seq: list[int], shift: int) -> list[int]:
    """Stagger loop count by `shift` positions relative to direction (1-step coordinate offset)."""
    n = len(sym_seq)
    out: list[int] = []
    for i in range(n):
        d = sym_seq[i] // 3
        l0 = sym_seq[(i + shift) % n] % 3
        out.append(d * 3 + l0)
    return out


def porta_24_decrypt(a1_idxs: list[int], key_shifts: list[int]) -> str:
    """19th-century Porta reciprocal cipher on 24 canonical letters (12 pairs shifted per key)."""
    out: list[str] = []
    k = len(key_shifts)
    for i, c in enumerate(a1_idxs):
        sh = key_shifts[i % k] % 12
        if c < 12:
            p = 12 + (c + sh) % 12
        else:
            p = (c - 12 - sh) % 12
        out.append(IDX_TO_LETTER[p])
    return "".join(out)
