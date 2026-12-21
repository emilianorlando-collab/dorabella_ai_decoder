"""Exact cryptographic kernel for the Dorabella 4-alphabet rotating cipher.

This kernel enforces the mathematical ground truth of the symbolic model:
- strict per-alphabet bijection across 4 rotating alphabets;
- 24-letter canonical alphabet merging I/J and U/V;
- Alphabet 1 mapping from `dorabella_data.ALPHABET1_MAP`;
- explicit ambiguous symbol orientations with exact backtracking validation;
- dynamic coupled-variable hypergraph extraction.

It also supports controlled diagnostic hypothesis modes so the multi-agent
swarm can stress-test structural assumptions without ever mixing relaxed
diagnostics with strict H0 candidates. All private anchors/masks are loaded
exclusively through `dorabella_data` (and optional local `dorabella_private_data.py`).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence

from dorabella.dorabella_data import (
    ALPHABET1_MAP,
    CANONICAL_LETTERS,
    DIRECTIONS,
    ROW_LENGTHS,
    ROW_SYMBOLS,
    SKELETONS,
    DorabellaPosition,
    canonicalize_letter,
    canonicalize_text,
)
from dorabella.dorabella_constraints import (
    CipherState,
    build_positions,
    normalize_symbol,
)


class HypothesisMode(str, Enum):
    """Controlled experimental modes for the agentic swarm."""

    STRICT_H0 = "strict_h0"
    """Exact transcription, global 4-cycle, active skeleton masks, no row-wrap."""

    ROW_WRAP_H1 = "row_wrap_h1"
    """Exact transcription, global 4-cycle, active skeleton masks, words may wrap rows."""

    ORIENTATION_TOL_H2 = "orientation_tol_h2"
    """Adds 45-degree compass neighbor tolerance on the highest-pressure repeated symbol."""

    ANCHOR_FREE_H3 = "anchor_free_h3"
    """Keeps Alphabet 1 constraints only, releasing optional skeleton mask overrides."""


def compass_neighbors(sym: str) -> tuple[str, ...]:
    """Return symbol plus its two 45-degree compass neighbors with same loop count."""
    sym = normalize_symbol(sym)
    loops = sym[0]
    direction = sym[1:]
    if direction not in DIRECTIONS:
        return (sym,)
    idx = DIRECTIONS.index(direction)
    prev_dir = DIRECTIONS[(idx - 1) % len(DIRECTIONS)]
    next_dir = DIRECTIONS[(idx + 1) % len(DIRECTIONS)]
    return (sym, f"{loops}{prev_dir}", f"{loops}{next_dir}")


@dataclass(frozen=True)
class CoupledVariable:
    """A symbol (or ambiguous symbol group) in A2/A3/A4 coupled across positions."""

    var_id: str
    alphabet_index: int  # 0..3
    symbol_token: str
    positions: tuple[int, ...]  # 0-based global indices
    overlapping_positions: tuple[int, ...]


@dataclass(frozen=True)
class ValidationReport:
    valid: bool
    mode: HypothesisMode
    rows: tuple[str, ...]
    state: CipherState | None
    chosen_symbols: tuple[str, ...]
    errors: tuple[str, ...]
    orientation_relaxations_used: int = 0


@dataclass
class CipherModel:
    mode: HypothesisMode
    positions: tuple[DorabellaPosition, ...]
    base_state: CipherState
    forced_letters: dict[int, str]
    coupled_vars: tuple[CoupledVariable, ...]
    row_offsets: tuple[int, ...]
    row_lengths: tuple[int, ...] = tuple(ROW_LENGTHS)

    def template_rows(self) -> list[str]:
        chars = [self.forced_letters.get(p.global_index, "_") for p in self.positions]
        out: list[str] = []
        for offset, length in zip(self.row_offsets, self.row_lengths):
            out.append("".join(chars[offset : offset + length]))
        return out

    def row_positions(self, row_1based: int) -> tuple[DorabellaPosition, ...]:
        offset = self.row_offsets[row_1based - 1]
        length = self.row_lengths[row_1based - 1]
        return self.positions[offset : offset + length]


def _build_anchor_free_skeletons() -> list[str]:
    """Build neutral blank skeletons matching ROW_LENGTHS (retains A1 constraints only)."""
    return ["_" * n for n in ROW_LENGTHS]


def _build_orientation_tolerant_symbols(skeletons: Sequence[str]) -> list[list[str]]:
    """Dynamically expand 45-degree orientation tolerance on the highest-pressure repeated slot.

    Selects the repeated single-option symbol in A2/A3/A4 whose occurrences sit
    adjacent to the highest count of constrained skeleton positions, avoiding any
    hardcoded position assumptions.
    """
    rows = [list(r) for r in ROW_SYMBOLS]
    raw_positions = build_positions(rows, skeletons)

    # Identify single-option symbols in A2/A3/A4 that appear multiple times
    occ_by_key: dict[tuple[int, str], list[DorabellaPosition]] = {}
    for pos in raw_positions:
        if pos.alphabet_index == 0 or len(pos.symbol_options) != 1:
            continue
        if pos.allowed_letters is not None and len(pos.allowed_letters) == 1:
            continue
        key = (pos.alphabet_index, pos.symbol_options[0])
        occ_by_key.setdefault(key, []).append(pos)

    # Score each repeated symbol by local anchor density around its occurrences
    best_target: DorabellaPosition | None = None
    best_pressure = -1
    pos_by_idx = {p.global_index: p for p in raw_positions}
    for (_alpha, _sym), occs in occ_by_key.items():
        if len(occs) < 2:
            continue
        for pos in occs:
            pressure = 0
            for delta in (-2, -1, 1, 2):
                nb = pos_by_idx.get(pos.global_index + delta)
                if nb is not None and nb.row == pos.row:
                    if nb.allowed_letters is not None and len(nb.allowed_letters) == 1:
                        pressure += 2
                    elif nb.alphabet_index == 0:
                        pressure += 1
            if pressure > best_pressure:
                best_pressure = pressure
                best_target = pos

    if best_target is not None:
        expanded = "/".join(compass_neighbors(best_target.symbol_options[0]))
        rows[best_target.row - 1][best_target.col - 1] = expanded
    return rows


class CipherKernel:
    """Exact cryptographic constraint engine shared by all 56 agents."""

    def __init__(self, mode: HypothesisMode = HypothesisMode.STRICT_H0) -> None:
        self.mode = mode
        self.model = self._build_model(mode)
        self.positions_by_index = {p.global_index: p for p in self.model.positions}

    def _build_model(self, mode: HypothesisMode) -> CipherModel:
        if mode == HypothesisMode.ANCHOR_FREE_H3:
            row_symbols = ROW_SYMBOLS
            skeletons = _build_anchor_free_skeletons()
        elif mode == HypothesisMode.ORIENTATION_TOL_H2:
            skeletons = SKELETONS
            row_symbols = _build_orientation_tolerant_symbols(skeletons)
        else:
            row_symbols = ROW_SYMBOLS
            skeletons = SKELETONS

        raw_positions = build_positions(row_symbols, skeletons)
        fixed_positions: list[DorabellaPosition] = []
        for pos in raw_positions:
            allowed = pos.allowed_letters
            if pos.alphabet_index == 0:
                a1_possible = frozenset(
                    ALPHABET1_MAP[s] for s in pos.symbol_options if s in ALPHABET1_MAP
                )
                if allowed is not None:
                    inter = allowed & a1_possible
                    if inter:
                        allowed = inter
                else:
                    allowed = a1_possible
            fixed_positions.append(
                DorabellaPosition(
                    row=pos.row,
                    col=pos.col,
                    global_index=pos.global_index,
                    alphabet_index=pos.alphabet_index,
                    symbol_options=pos.symbol_options,
                    allowed_letters=allowed,
                )
            )

        base_state = CipherState()
        for sym, letter in ALPHABET1_MAP.items():
            base_state.bind(0, sym, letter)

        for pos in fixed_positions:
            if pos.allowed_letters is not None and len(pos.allowed_letters) == 1:
                letter = next(iter(pos.allowed_letters))
                if len(pos.symbol_options) == 1:
                    base_state.bind(pos.alphabet_index, pos.symbol_options[0], letter)

        forced = self.propagate(base_state, fixed_positions, {})
        if forced is None:
            forced = {}

        coupled = self._build_coupled_variables(fixed_positions, forced)

        offsets: list[int] = []
        cur = 0
        for n in ROW_LENGTHS:
            offsets.append(cur)
            cur += n

        return CipherModel(
            mode=mode,
            positions=tuple(fixed_positions),
            base_state=base_state,
            forced_letters=forced,
            coupled_vars=tuple(coupled),
            row_offsets=tuple(offsets),
        )

    def _build_coupled_variables(
        self,
        positions: Sequence[DorabellaPosition],
        forced: dict[int, str],
    ) -> list[CoupledVariable]:
        groups: dict[tuple[int, str], list[int]] = {}
        for pos in positions:
            if pos.global_index in forced or pos.alphabet_index == 0:
                continue
            key = (pos.alphabet_index, "/".join(pos.symbol_options))
            groups.setdefault(key, []).append(pos.global_index)

        out: list[CoupledVariable] = []
        vid = 0
        for (alpha, token), idxs in sorted(groups.items(), key=lambda x: (-len(x[1]), x[0])):
            opts = set(token.split("/"))
            overlaps = sorted(
                p.global_index
                for p in positions
                if p.alphabet_index == alpha
                and p.global_index not in idxs
                and bool(opts & set(p.symbol_options))
            )
            if len(idxs) > 1 or overlaps:
                vid += 1
                out.append(
                    CoupledVariable(
                        var_id=f"v{vid}",
                        alphabet_index=alpha,
                        symbol_token=token,
                        positions=tuple(idxs),
                        overlapping_positions=tuple(overlaps),
                    )
                )
        return out

    def forced_letter(self, state: CipherState, pos: DorabellaPosition) -> str | None:
        """Return unique forced letter for a position, honoring both state and skeleton."""
        if pos.allowed_letters is not None and len(pos.allowed_letters) == 1:
            return next(iter(pos.allowed_letters))
        mapped_opts: list[str | None] = [
            state.maps[pos.alphabet_index].get(sym) for sym in pos.symbol_options
        ]
        valid_letters: set[str] = set()
        has_unmapped = False
        for sym, mapped in zip(pos.symbol_options, mapped_opts):
            if mapped is None:
                candidates = pos.allowed_letters if pos.allowed_letters is not None else set(CANONICAL_LETTERS)
                if any(ch not in state.inverse[pos.alphabet_index] for ch in candidates):
                    has_unmapped = True
            else:
                if pos.allowed_letters is None or mapped in pos.allowed_letters:
                    valid_letters.add(mapped)
        if not has_unmapped and len(valid_letters) == 1:
            return next(iter(valid_letters))
        return None

    def propagate(
        self,
        state: CipherState,
        positions: Sequence[DorabellaPosition] | None = None,
        assignment: dict[int, str] | None = None,
    ) -> dict[int, str] | None:
        """Fixed-point constraint propagation (zero-copy inner loop). Returns None on contradiction."""
        pos_list = positions if positions is not None else self.model.positions
        out = {idx: canonicalize_letter(ch) for idx, ch in (assignment or {}).items()}
        maps = state.maps
        inv = state.inverse

        changed = True
        while changed:
            changed = False
            for pos in pos_list:
                a_idx = pos.alphabet_index
                amap = maps[a_idx]
                ainv = inv[a_idx]
                cur = out.get(pos.global_index)
                if cur is not None:
                    if pos.allowed_letters is not None and cur not in pos.allowed_letters:
                        return None
                    feasible_sym: str | None = None
                    feasible_count = 0
                    for s in pos.symbol_options:
                        fwd = amap.get(s)
                        rev = ainv.get(cur)
                        if (fwd is None or fwd == cur) and (rev is None or rev == s):
                            feasible_sym = s
                            feasible_count += 1
                            if feasible_count > 1:
                                break
                    if feasible_count == 0:
                        return None
                    if feasible_count == 1 and feasible_sym is not None:
                        if amap.get(feasible_sym) != cur:
                            amap[feasible_sym] = cur
                            ainv[cur] = feasible_sym
                            changed = True
                    continue

                forced: str | None = None
                if pos.allowed_letters is not None and len(pos.allowed_letters) == 1:
                    forced = next(iter(pos.allowed_letters))
                elif len(pos.symbol_options) == 1:
                    forced = amap.get(pos.symbol_options[0])
                else:
                    seen_letter: str | None = None
                    all_mapped = True
                    for s in pos.symbol_options:
                        m = amap.get(s)
                        if m is None:
                            all_mapped = False
                            break
                        if pos.allowed_letters is not None and m not in pos.allowed_letters:
                            continue
                        if seen_letter is None:
                            seen_letter = m
                        elif seen_letter != m:
                            seen_letter = None
                            all_mapped = False
                            break
                    if all_mapped and seen_letter is not None:
                        forced = seen_letter

                if forced is not None:
                    if pos.allowed_letters is not None and forced not in pos.allowed_letters:
                        return None
                    if not self.can_realize(state, pos, forced):
                        return None
                    out[pos.global_index] = forced
                    changed = True
        return out

    def can_realize(self, state: CipherState, pos: DorabellaPosition, letter: str) -> bool:
        letter = canonicalize_letter(letter)
        if letter not in CANONICAL_LETTERS:
            return False
        if pos.allowed_letters is not None and letter not in pos.allowed_letters:
            return False
        for sym in pos.symbol_options:
            fwd = state.maps[pos.alphabet_index].get(sym)
            rev = state.inverse[pos.alphabet_index].get(letter)
            if (fwd is None or fwd == letter) and (rev is None or rev == sym):
                return True
        return False

    def allowed_letters_for_pos(self, state: CipherState, pos: DorabellaPosition) -> list[str]:
        """All canonical letters currently realizable at `pos` under `state`."""
        domain = sorted(pos.allowed_letters) if pos.allowed_letters is not None else list(CANONICAL_LETTERS)
        return [ch for ch in domain if self.can_realize(state, pos, ch)]

    def apply_partial_word(
        self,
        state: CipherState,
        assignment: dict[int, str],
        global_start: int,
        word: str,
        max_variants: int = 8,
    ) -> list[tuple[CipherState, dict[int, str]]]:
        """Apply a canonicalized word starting at global_start, returning all valid state variants."""
        canon = canonicalize_text(word)
        positions = self.model.positions
        if global_start < 0 or global_start + len(canon) > len(positions):
            return []

        for rel, ch in enumerate(canon):
            g_idx = global_start + rel
            pos = positions[g_idx]
            if pos.allowed_letters is not None and ch not in pos.allowed_letters:
                return []
            existing = assignment.get(g_idx)
            if existing is not None and existing != ch:
                return []

        variants: list[tuple[CipherState, dict[int, str]]] = [(state.clone(), dict(assignment))]
        for rel, ch in enumerate(canon):
            g_idx = global_start + rel
            pos = positions[g_idx]
            a_idx = pos.alphabet_index
            next_variants: list[tuple[CipherState, dict[int, str]]] = []
            for cur_st, cur_asg in variants:
                existing = cur_asg.get(g_idx)
                if existing is not None and existing != ch:
                    continue
                if len(pos.symbol_options) == 1:
                    sym = pos.symbol_options[0]
                    fwd = cur_st.maps[a_idx].get(sym)
                    rev = cur_st.inverse[a_idx].get(ch)
                    if (fwd is not None and fwd != ch) or (rev is not None and rev != sym):
                        continue
                    if fwd != ch:
                        cur_st.maps[a_idx][sym] = ch
                        cur_st.inverse[a_idx][ch] = sym
                    cur_asg[g_idx] = ch
                    next_variants.append((cur_st, cur_asg))
                else:
                    for sym in pos.symbol_options:
                        fwd = cur_st.maps[a_idx].get(sym)
                        rev = cur_st.inverse[a_idx].get(ch)
                        if (fwd is not None and fwd != ch) or (rev is not None and rev != sym):
                            continue
                        trial_st = cur_st.clone()
                        trial_st.maps[a_idx][sym] = ch
                        trial_st.inverse[a_idx][ch] = sym
                        trial_asg = dict(cur_asg)
                        trial_asg[g_idx] = ch
                        next_variants.append((trial_st, trial_asg))
                        if len(next_variants) >= max_variants:
                            break
                if len(next_variants) >= max_variants:
                    break
            variants = next_variants
            if not variants:
                return []

        out: list[tuple[CipherState, dict[int, str]]] = []
        seen: set[tuple[tuple[tuple[str, str], ...], ...]] = set()
        for cur_st, cur_asg in variants:
            prop = self.propagate(cur_st, positions, cur_asg)
            if prop is None:
                continue
            sig = tuple(tuple(sorted(m.items())) for m in cur_st.maps)
            if sig in seen:
                continue
            seen.add(sig)
            out.append((cur_st, prop))
            if len(out) >= max_variants:
                break
        return out

    def validate_full_plaintext(self, rows: Sequence[str]) -> ValidationReport:
        """Exact backtracking validator for a complete 87-character plaintext."""
        clean_rows = tuple(canonicalize_text(r) for r in rows)
        if len(clean_rows) != 3:
            return ValidationReport(False, self.mode, clean_rows, None, (), ("expected 3 rows",))
        errors: list[str] = []
        for idx, (row, exp_len) in enumerate(zip(clean_rows, ROW_LENGTHS), start=1):
            if len(row) != exp_len:
                errors.append(f"R{idx} length {len(row)} != {exp_len}")
        if errors:
            return ValidationReport(False, self.mode, clean_rows, None, (), tuple(errors))

        flat = "".join(clean_rows)
        state = self.model.base_state.clone()
        chosen: list[str] = [""] * len(flat)
        ambiguous_indices: list[int] = []

        for idx, (ch, pos) in enumerate(zip(flat, self.model.positions)):
            if pos.allowed_letters is not None and ch not in pos.allowed_letters:
                errors.append(
                    f"pos {idx+1} (R{pos.row}C{pos.col}): {ch} not in {sorted(pos.allowed_letters)}"
                )
                continue
            if len(pos.symbol_options) == 1:
                sym = pos.symbol_options[0]
                if not state.bind(pos.alphabet_index, sym, ch):
                    errors.append(
                        f"pos {idx+1} (R{pos.row}C{pos.col}): A{pos.alphabet_index+1}:{sym}->{ch} collides"
                    )
                else:
                    chosen[idx] = sym
            else:
                ambiguous_indices.append(idx)

        if errors:
            return ValidationReport(False, self.mode, clean_rows, None, (), tuple(errors))

        solution_state: list[CipherState] = []
        solution_chosen: list[list[str]] = []

        def backtrack(k: int, cur_state: CipherState) -> bool:
            if k == len(ambiguous_indices):
                solution_state.append(cur_state)
                solution_chosen.append(list(chosen))
                return True
            idx = ambiguous_indices[k]
            pos = self.model.positions[idx]
            ch = flat[idx]
            for sym in pos.symbol_options:
                nxt = cur_state.clone()
                if nxt.bind(pos.alphabet_index, sym, ch):
                    chosen[idx] = sym
                    if backtrack(k + 1, nxt):
                        return True
                    chosen[idx] = ""
            return False

        if not backtrack(0, state):
            return ValidationReport(
                False,
                self.mode,
                clean_rows,
                None,
                (),
                ("bijection contradiction across ambiguous symbol orientations",),
            )

        relaxations = 0
        if self.mode == HypothesisMode.ORIENTATION_TOL_H2:
            orig_flat = [tok for row in ROW_SYMBOLS for tok in row]
            for idx, sym in enumerate(solution_chosen[0]):
                orig_opts = {normalize_symbol(x) for x in orig_flat[idx].split("/")}
                if sym not in orig_opts:
                    relaxations += 1

        return ValidationReport(
            valid=True,
            mode=self.mode,
            rows=clean_rows,
            state=solution_state[0],
            chosen_symbols=tuple(solution_chosen[0]),
            errors=(),
            orientation_relaxations_used=relaxations,
        )

    def render_rows(self, state: CipherState, assignment: dict[int, str]) -> list[str]:
        chars: list[str] = []
        for pos in self.model.positions:
            ch = assignment.get(pos.global_index)
            if ch is None:
                ch = self.forced_letter(state, pos)
            chars.append(ch if ch is not None else "_")
        out: list[str] = []
        for offset, length in zip(self.model.row_offsets, self.model.row_lengths):
            out.append("".join(chars[offset : offset + length]))
        return out

    def complete_state_bijections(self, state: CipherState, assignment: dict[int, str]) -> list[dict[str, str]]:
        return [dict(sorted(m.items())) for m in state.maps]
