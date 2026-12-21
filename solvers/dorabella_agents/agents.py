"""56 Specialized AI Agents across 7 Divisions for Dorabella Cryptanalysis.

Every agent has a distinct computational role, reads from and publishes to the
shared SwarmBlackboard, and respects CipherKernel's exact 4-alphabet bijection
constraints.
"""

from __future__ import annotations

import json
import math
import os
import random
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from dorabella.dorabella_constraints import CipherState
from dorabella.dorabella_data import CANONICAL_LETTERS, ROW_LENGTHS, canonicalize_text

from .blackboard import (
    AgentCritique,
    BottleneckDiagnosis,
    RowTiling,
    SwarmBlackboard,
    SwarmCandidate,
)
from .cipher_kernel import CipherKernel, HypothesisMode
from .lexicon_engine import LexiconEngine, WordEntry
from .llm_client import LLMClient


@dataclass
class AgentContext:
    kernel: CipherKernel
    lexicon: LexiconEngine
    blackboard: SwarmBlackboard
    round_num: int
    rng: random.Random
    budget_scale: float = 1.0  # >1.0 for deeper search, <1.0 for fast runs
    llm_client: LLMClient | None = None


class BaseAgent:
    """Base interface for every agent in the 56-agent Dorabella Swarm."""

    def __init__(self, agent_id: str, name: str, division: str, specialty: str) -> None:
        self.agent_id = agent_id
        self.name = name
        self.division = division
        self.specialty = specialty

    def run(self, ctx: AgentContext) -> dict[str, Any]:
        raise NotImplementedError


# =============================================================================
# Helper utilities shared across search & synthesis agents
# =============================================================================

import threading

_SPAN_CACHE_LOCK = threading.Lock()
_SPAN_WORD_CACHE: dict[tuple[str, int, bool, int], dict[int, tuple[WordEntry, ...]]] = {}


def _cached_base_row_words(
    kernel: CipherKernel,
    lexicon: LexiconEngine,
    row_1based: int,
    max_word_len: int,
    allow_tier2: bool,
) -> dict[int, tuple[WordEntry, ...]]:
    """Pre-compute compatible words per start column ONCE per (mode, row)."""
    cache_key = (kernel.mode.value, row_1based, allow_tier2, max_word_len)
    with _SPAN_CACHE_LOCK:
        hit = _SPAN_WORD_CACHE.get(cache_key)
        if hit is not None:
            return hit

    row_len = kernel.model.row_lengths[row_1based - 1]
    row_pos = kernel.model.row_positions(row_1based)
    base_forced = kernel.model.forced_letters
    base_masks: list[frozenset[str] | None] = [
        frozenset({base_forced[p.global_index]}) if p.global_index in base_forced else p.allowed_letters
        for p in row_pos
    ]

    by_start: dict[int, tuple[WordEntry, ...]] = {}
    for start in range(row_len):
        collected: list[WordEntry] = []
        max_end = min(row_len, start + max_word_len)
        for end in range(start + 1, max_end + 1):
            length = end - start
            window = base_masks[start:end]
            t1_hits: list[WordEntry] = []
            for entry in lexicon.tier1_by_length.get(length, ()):
                ok = True
                for ch, mask in zip(entry.canon, window):
                    if mask is not None and ch not in mask:
                        ok = False
                        break
                if ok:
                    t1_hits.append(entry)
                    if len(t1_hits) >= 24:
                        break
            collected.extend(t1_hits)

            # Only consult Tier-2 dictionary when Tier-1 has sparse matches (< 4) for this span
            if allow_tier2 and len(t1_hits) < 4 and length >= 3:
                t2_hits: list[WordEntry] = []
                for entry in lexicon.by_length.get(length, ()):
                    if entry.tier == 1:
                        continue
                    ok = True
                    for ch, mask in zip(entry.canon, window):
                        if mask is not None and ch not in mask:
                            ok = False
                            break
                    if ok:
                        t2_hits.append(entry)
                        if len(t2_hits) >= 6:
                            break
                collected.extend(t2_hits)
        by_start[start] = tuple(collected)

    with _SPAN_CACHE_LOCK:
        _SPAN_WORD_CACHE[cache_key] = by_start
    return by_start


def _row_beam_tiling(
    kernel: CipherKernel,
    lexicon: LexiconEngine,
    row_1based: int,
    base_state: CipherState,
    base_assignment: dict[int, str],
    *,
    beam_width: int = 24,
    max_word_len: int = 10,
    per_span_words: int = 8,
    theme_words: set[str] | None = None,
    forced_prefix: str | None = None,
    forced_substring: tuple[int, str] | None = None,  # (0-based col, word)
    allow_tier2: bool = True,
    rng: random.Random | None = None,
) -> list[tuple[float, CipherState, dict[int, str], tuple[str, ...], tuple[str, ...]]]:
    """Bijection-exact left-to-right lexical beam over a single Dorabella row."""
    offset = kernel.model.row_offsets[row_1based - 1]
    row_len = kernel.model.row_lengths[row_1based - 1]
    row_pos = kernel.model.row_positions(row_1based)

    seed_state = base_state.clone()
    seed_asg = dict(base_assignment)

    if forced_prefix:
        variants = kernel.apply_partial_word(seed_state, seed_asg, offset, forced_prefix, max_variants=4)
        if not variants:
            return []
        seed_state, seed_asg = variants[0]

    if forced_substring is not None:
        col0, subword = forced_substring
        variants = kernel.apply_partial_word(seed_state, seed_asg, offset + col0, subword, max_variants=4)
        if not variants:
            return []
        seed_state, seed_asg = variants[0]

    # Fast lookup from cached base spans + dynamic filter against seed_asg
    cached_by_start = _cached_base_row_words(kernel, lexicon, row_1based, max_word_len, allow_tier2)
    slot_fixed: list[str | None] = [seed_asg.get(p.global_index) for p in row_pos]

    words_at_start: dict[int, list[WordEntry]] = {}
    for start in range(row_len):
        cands: list[tuple[float, WordEntry]] = []
        for entry in cached_by_start.get(start, ()):
            length = len(entry.canon)
            # Check compatibility with seed_asg
            ok = True
            for rel, ch in enumerate(entry.canon):
                fixed = slot_fixed[start + rel]
                if fixed is not None and fixed != ch:
                    ok = False
                    break
            if not ok:
                continue
            sc = entry.weight * (0.65 + 0.35 * length)
            if entry.tier == 2:
                sc = sc * 0.42 - 1.15
            if length == 1:
                sc -= 0.90
            if theme_words and entry.canon in theme_words:
                sc += 1.45
            if rng is not None:
                sc += rng.uniform(-0.12, 0.12)
            cands.append((sc, entry))
        cands.sort(key=lambda x: x[0], reverse=True)
        words_at_start[start] = [e for _s, e in cands[: max(per_span_words * 3, 22)]]

    # Beam search across columns 0..row_len
    # State tuple: (score, CipherState, assignment, words, displays)
    layers: dict[int, list[tuple[float, CipherState, dict[int, str], tuple[str, ...], tuple[str, ...]]]] = {
        0: [(0.0, seed_state, seed_asg, (), ())]
    }

    for col in range(row_len):
        current = layers.get(col)
        if not current:
            continue
        current.sort(key=lambda item: item[0], reverse=True)
        current = current[:beam_width]

        for cur_score, cur_st, cur_asg, cur_words, cur_disps in current:
            expanded_any = False
            for entry in words_at_start.get(col, ()):
                end_col = col + len(entry.canon)
                variants = kernel.apply_partial_word(cur_st, cur_asg, offset + col, entry.canon, max_variants=2)
                if not variants:
                    continue
                expanded_any = True
                step_score = entry.weight * (0.65 + 0.35 * len(entry.canon)) - 0.55
                if entry.tier == 2:
                    step_score = step_score * 0.40 - 1.20
                if len(entry.canon) == 1:
                    step_score -= 0.85
                if theme_words and entry.canon in theme_words:
                    step_score += 1.25
                for nxt_st, nxt_asg in variants:
                    layers.setdefault(end_col, []).append(
                        (
                            cur_score + step_score,
                            nxt_st,
                            nxt_asg,
                            cur_words + (entry.canon,),
                            cur_disps + (entry.display,),
                        )
                    )

            # Fallback single-letter advance if stuck (heavily penalized so complete solutions still form)
            if not expanded_any or col + 1 not in layers:
                pos = row_pos[col]
                allowed = kernel.allowed_letters_for_pos(cur_st, pos)
                # Prefer common English letters E,T,A,O,I,N,S,H,R
                order = "ETAOINSHRDLCUMWFGYPBVKXQZ"
                allowed.sort(key=lambda ch: order.find(ch) if ch in order else 99)
                for ch in allowed[:3]:
                    variants = kernel.apply_partial_word(cur_st, cur_asg, offset + col, ch, max_variants=1)
                    for nxt_st, nxt_asg in variants:
                        layers.setdefault(col + 1, []).append(
                            (
                                cur_score - 3.60,
                                nxt_st,
                                nxt_asg,
                                cur_words + (ch,),
                                cur_disps + (f"[{ch}]",),
                            )
                        )

        # Prune reachable upcoming layers to keep runtime crisp
        for nxt_col in range(col + 1, min(row_len + 1, col + max_word_len + 1)):
            if nxt_col in layers and len(layers[nxt_col]) > beam_width * 3:
                layers[nxt_col].sort(key=lambda x: x[0], reverse=True)
                # Deduplicate by row text prefix
                deduped = []
                seen_txt = set()
                for item in layers[nxt_col]:
                    key = "".join(item[3])
                    if key in seen_txt:
                        continue
                    seen_txt.add(key)
                    deduped.append(item)
                    if len(deduped) >= beam_width:
                        break
                layers[nxt_col] = deduped

    completed = layers.get(row_len, [])
    completed.sort(key=lambda item: item[0], reverse=True)
    unique = []
    seen = set()
    for item in completed:
        txt = "".join(item[3])
        if txt in seen:
            continue
        seen.add(txt)
        unique.append(item)
        if len(unique) >= beam_width:
            break
    return unique


def _complete_state_greedily_to_candidate(
    kernel: CipherKernel,
    lexicon: LexiconEngine,
    state: CipherState,
    assignment: dict[int, str],
    *,
    author_agent: str,
    strategy: str,
    row_order: tuple[int, int, int] = (3, 2, 1),
    beam_width: int = 10,
    theme_words: set[str] | None = None,
    rng: random.Random | None = None,
) -> list[SwarmCandidate]:
    """Complete any partial state across all 3 rows into strictly validated SwarmCandidates."""
    frontier: list[tuple[float, CipherState, dict[int, str]]] = [(0.0, state.clone(), dict(assignment))]

    for row_num in row_order:
        nxt_frontier: list[tuple[float, CipherState, dict[int, str]]] = []
        for sc, cur_st, cur_asg in frontier[: max(4, beam_width // 2)]:
            # Check if row is already fully assigned
            row_pos = kernel.model.row_positions(row_num)
            if all(p.global_index in cur_asg for p in row_pos):
                row_txt = "".join(cur_asg[p.global_index] for p in row_pos)
                seg = lexicon.segment_text(row_txt, theme_bonus_words=theme_words)
                nxt_frontier.append((sc + seg.score, cur_st, cur_asg))
                continue
            tilings = _row_beam_tiling(
                kernel,
                lexicon,
                row_num,
                cur_st,
                cur_asg,
                beam_width=max(6, beam_width),
                per_span_words=6,
                theme_words=theme_words,
                rng=rng,
            )
            for t_sc, t_st, t_asg, _w, _d in tilings[: max(4, beam_width // 2)]:
                nxt_frontier.append((sc + t_sc, t_st, t_asg))
        if not nxt_frontier:
            return []
        nxt_frontier.sort(key=lambda x: x[0], reverse=True)
        # Deduplicate by rendered text
        deduped = []
        seen = set()
        for item in nxt_frontier:
            key = "|".join(kernel.render_rows(item[1], item[2]))
            if key in seen:
                continue
            seen.add(key)
            deduped.append(item)
            if len(deduped) >= beam_width:
                break
        frontier = deduped

    out: list[SwarmCandidate] = []
    row_wrap = kernel.mode == HypothesisMode.ROW_WRAP_H1
    for _sc, fin_st, fin_asg in frontier:
        rows = kernel.render_rows(fin_st, fin_asg)
        if any("_" in r for r in rows):
            continue
        val = kernel.validate_full_plaintext(rows)
        if not val.valid or val.state is None:
            continue
        total_score, segs = lexicon.score_three_rows(val.rows, row_wrap=row_wrap, theme_bonus_words=theme_words)
        if row_wrap:
            spaced = (" ".join(segs[0].displays),)
            tier1_ratio = segs[0].tier1_char_ratio
            unknown_chars = segs[0].unknown_chars
            has_verbs = 3 if segs[0].has_verb else 0
            bigrams = segs[0].bigram_hits
            fluency = segs[0].trigram_fluency
        else:
            spaced = tuple(" ".join(s.displays) for s in segs)
            tier1_ratio = sum(s.tier1_char_ratio * len(r) for s, r in zip(segs, val.rows)) / 87.0
            unknown_chars = sum(s.unknown_chars for s in segs)
            has_verbs = sum(1 for s in segs if s.has_verb)
            bigrams = sum(s.bigram_hits for s in segs)
            fluency = sum(s.trigram_fluency for s in segs) / 3.0

        out.append(
            SwarmCandidate(
                candidate_id="",
                mode=kernel.mode,
                rows=(val.rows[0], val.rows[1], val.rows[2]),
                spaced_rows=spaced,
                bijection_maps=[dict(sorted(m.items())) for m in val.state.maps],
                chosen_symbols=val.chosen_symbols,
                base_score=total_score,
                tier1_ratio=tier1_ratio,
                unknown_chars=unknown_chars,
                has_verbs_count=has_verbs,
                bigram_hits=bigrams,
                trigram_fluency=fluency,
                author_agent=author_agent,
                strategy=strategy,
                orientation_relaxations=val.orientation_relaxations_used,
            )
        )
    return out


def _evaluate_and_register_rows(
    ctx: AgentContext,
    rows: Sequence[str],
    author_agent: str,
    strategy: str,
    theme_words: set[str] | None = None,
) -> SwarmCandidate | None:
    val = ctx.kernel.validate_full_plaintext(rows)
    if not val.valid or val.state is None:
        return None
    row_wrap = ctx.kernel.mode == HypothesisMode.ROW_WRAP_H1
    total_score, segs = ctx.lexicon.score_three_rows(val.rows, row_wrap=row_wrap, theme_bonus_words=theme_words)
    if row_wrap:
        spaced = (" ".join(segs[0].displays),)
        tier1_ratio = segs[0].tier1_char_ratio
        unknown_chars = segs[0].unknown_chars
        has_verbs = 3 if segs[0].has_verb else 0
        bigrams = segs[0].bigram_hits
        fluency = segs[0].trigram_fluency
    else:
        spaced = tuple(" ".join(s.displays) for s in segs)
        tier1_ratio = sum(s.tier1_char_ratio * len(r) for s, r in zip(segs, val.rows)) / 87.0
        unknown_chars = sum(s.unknown_chars for s in segs)
        has_verbs = sum(1 for s in segs if s.has_verb)
        bigrams = sum(s.bigram_hits for s in segs)
        fluency = sum(s.trigram_fluency for s in segs) / 3.0

    cand = SwarmCandidate(
        candidate_id="",
        mode=ctx.kernel.mode,
        rows=(val.rows[0], val.rows[1], val.rows[2]),
        spaced_rows=spaced,
        bijection_maps=[dict(sorted(m.items())) for m in val.state.maps],
        chosen_symbols=val.chosen_symbols,
        base_score=total_score,
        tier1_ratio=tier1_ratio,
        unknown_chars=unknown_chars,
        has_verbs_count=has_verbs,
        bigram_hits=bigrams,
        trigram_fluency=fluency,
        author_agent=author_agent,
        strategy=strategy,
        orientation_relaxations=val.orientation_relaxations_used,
    )
    return ctx.blackboard.add_candidate(cand)


# =============================================================================
# DIVISION 1: Cryptographic & Structural Analysis Agents (8 agents)
# =============================================================================

class CipherTopologyAgent(BaseAgent):
    def run(self, ctx: AgentContext) -> dict[str, Any]:
        model = ctx.kernel.model
        multi = [cv for cv in model.coupled_vars if len(cv.positions) > 1]
        payload = {
            "total_positions": len(model.positions),
            "forced_positions": len(model.forced_letters),
            "unknown_positions": len(model.positions) - len(model.forced_letters),
            "coupled_variable_count": len(model.coupled_vars),
            "multi_occurrence_vars": [
                {
                    "var": cv.var_id,
                    "alphabet": cv.alphabet_index + 1,
                    "symbol": cv.symbol_token,
                    "positions": [p + 1 for p in cv.positions],
                }
                for cv in multi
            ],
            "template_rows": model.template_rows(),
        }
        ctx.blackboard.post_message(ctx.round_num, self.name, self.division, "topology", payload)
        return payload


class BijectionPropagationAgent(BaseAgent):
    def run(self, ctx: AgentContext) -> dict[str, Any]:
        model = ctx.kernel.model
        domain_sizes = {}
        for pos in model.positions:
            dom = ctx.kernel.allowed_letters_for_pos(model.base_state, pos)
            domain_sizes[pos.global_index + 1] = len(dom)
        log10_space = sum(math.log10(max(sz, 1)) for sz in domain_sizes.values())
        payload = {
            "fixed_slots": sum(1 for sz in domain_sizes.values() if sz == 1),
            "ambiguous_2_to_3_slots": sum(1 for sz in domain_sizes.values() if 2 <= sz <= 3),
            "free_slots": sum(1 for sz in domain_sizes.values() if sz > 3),
            "naive_log10_space": round(log10_space, 2),
        }
        ctx.blackboard.post_message(ctx.round_num, self.name, self.division, "ac3_domains", payload)
        return payload


class OrientationDisambiguatorAgent(BaseAgent):
    def run(self, ctx: AgentContext) -> dict[str, Any]:
        ambig = [
            {
                "pos": p.global_index + 1,
                "row": p.row,
                "col": p.col,
                "alphabet": p.alphabet_index + 1,
                "options": list(p.symbol_options),
            }
            for p in ctx.kernel.model.positions
            if len(p.symbol_options) > 1
        ]
        payload = {"ambiguous_position_count": len(ambig), "positions": ambig}
        ctx.blackboard.post_message(ctx.round_num, self.name, self.division, "orientations", payload)
        return payload


class SkeletonAnchorAuditAgent(BaseAgent):
    def run(self, ctx: AgentContext) -> dict[str, Any]:
        notes = []
        constrained_slots = 0
        ambiguous_masks = 0
        for p in ctx.kernel.model.positions:
            if p.allowed_letters is not None:
                if len(p.allowed_letters) == 1:
                    constrained_slots += 1
                else:
                    ambiguous_masks += 1
        notes.append(
            f"Active template has {constrained_slots} single-letter constrained slots and {ambiguous_masks} multi-option slots."
        )
        payload = {"audit_notes": notes, "mode": ctx.kernel.mode.value}
        ctx.blackboard.post_message(ctx.round_num, self.name, self.division, "anchor_audit", payload)
        return payload


class CoupledLockAnalystAgent(BaseAgent):
    """Dynamically analyzes high-degree cross-row coupled variables and shared adjacent locks."""

    def run(self, ctx: AgentContext) -> dict[str, Any]:
        model = ctx.kernel.model
        multi = [cv for cv in model.coupled_vars if len(cv.positions) >= 2]
        # Detect adjacent coupled pairs repeating across rows
        pos_to_var = {g_idx: cv.var_id for cv in multi for g_idx in cv.positions}
        shared_pairs: dict[tuple[str, str], list[int]] = {}
        for idx in range(len(model.positions) - 1):
            v_a = pos_to_var.get(idx)
            v_b = pos_to_var.get(idx + 1)
            if v_a and v_b:
                shared_pairs.setdefault((v_a, v_b), []).append(idx + 1)
        repeated_bigrams = {f"{a}+{b}": pos_list for (a, b), pos_list in shared_pairs.items() if len(pos_list) >= 2}

        # Seed mild English letter-frequency priors on top coupled variables
        common_order = ("E", "T", "A", "O", "I", "N", "S", "H", "R", "D", "L", "U")
        for cv in multi[:6]:
            used = set(model.base_state.inverse[cv.alphabet_index].keys())
            for rank, ch in enumerate(common_order):
                if ch not in used:
                    ctx.blackboard.bump_coupled_prior(cv.var_id, ch, max(0.2, 1.4 - rank * 0.1))

        payload = {
            "multi_occurrence_coupled_vars": len(multi),
            "repeated_adjacent_coupled_pairs": repeated_bigrams,
        }
        ctx.blackboard.post_message(ctx.round_num, self.name, self.division, "coupled_lock_analysis", payload)
        return payload


class CoupledBottleneckProverAgent(BaseAgent):
    """Dynamically checks whether any coupled variable creates a Tier-1 lexical bottleneck."""

    def run(self, ctx: AgentContext) -> dict[str, Any]:
        model = ctx.kernel.model
        if ctx.kernel.mode != HypothesisMode.STRICT_H0:
            payload = {"mode": ctx.kernel.mode.value, "bottlenecks_found": 0}
            ctx.blackboard.post_message(ctx.round_num, self.name, self.division, "bottleneck_analysis", payload)
            return payload

        tpl_rows = model.template_rows()
        checked = 0
        found = 0

        for cv in model.coupled_vars:
            if len(cv.positions) < 2 or "/" in cv.symbol_token:
                continue
            # Check local fixed-letter windows around each occurrence of cv
            windows: list[tuple[int, int, str]] = []
            for g_idx in cv.positions:
                pos = model.positions[g_idx]
                row_str = tpl_rows[pos.row - 1]
                col0 = pos.col - 1
                left_fixed = col0 > 0 and row_str[col0 - 1] != "_"
                right_fixed = col0 + 1 < len(row_str) and row_str[col0 + 1] != "_"
                if left_fixed or right_fixed:
                    windows.append((pos.row, col0, row_str))
            if len(windows) < 2:
                continue

            checked += 1
            used_in_alpha = set(model.base_state.inverse[cv.alphabet_index].keys())
            feasible_letters: list[str] = []
            for ch in CANONICAL_LETTERS:
                if ch in used_in_alpha:
                    continue
                all_ok = True
                for _r, col0, row_str in windows:
                    # Check if at least one Tier-1 word covers col0 with letter ch in its local row window
                    matched = False
                    row_len = len(row_str)
                    for start in range(max(0, col0 - 5), col0 + 1):
                        for end in range(col0 + 1, min(row_len, start + 8) + 1):
                            length = end - start
                            rel = col0 - start
                            for entry in ctx.lexicon.tier1_by_length.get(length, ()):
                                if entry.canon[rel] != ch:
                                    continue
                                ok = True
                                for k, wch in enumerate(entry.canon):
                                    fixed = row_str[start + k]
                                    if fixed != "_" and fixed != wch:
                                        ok = False
                                        break
                                if ok:
                                    matched = True
                                    break
                            if matched:
                                break
                        if matched:
                            break
                    if not matched:
                        all_ok = False
                        break
                if all_ok:
                    feasible_letters.append(ch)

            if len(feasible_letters) <= 2:
                found += 1
                pos_labels = [
                    f"R{model.positions[i].row}C{model.positions[i].col} (pos {i+1})"
                    for i in cv.positions
                ]
                ctx.blackboard.add_bottleneck(
                    BottleneckDiagnosis(
                        variable_id=cv.var_id,
                        alphabet=cv.alphabet_index + 1,
                        symbol=cv.symbol_token,
                        positions=pos_labels,
                        severity="CRITICAL" if len(feasible_letters) == 0 else "HIGH",
                        summary=(
                            f"Under strict H0, coupled variable {cv.var_id} (A{cv.alphabet_index+1}:{cv.symbol_token}) "
                            f"admits only {len(feasible_letters)} Tier-1 locally compatible letter(s) across its constrained occurrences."
                        ),
                        evidence={
                            "feasible_tier1_letters": feasible_letters,
                            "diagnostic_modes": ["row_wrap_h1", "orientation_tol_h2", "anchor_free_h3"],
                        },
                    )
                )

        payload = {"coupled_vars_audited": checked, "bottlenecks_found": found}
        ctx.blackboard.post_message(ctx.round_num, self.name, self.division, "bottleneck_analysis", payload)
        return payload


class FrequencyConsistencyAgent(BaseAgent):
    def run(self, ctx: AgentContext) -> dict[str, Any]:
        counts_per_alpha = {}
        for a in range(4):
            syms = [
                "/".join(p.symbol_options)
                for p in ctx.kernel.model.positions
                if p.alphabet_index == a
            ]
            freq: dict[str, int] = {}
            for s in syms:
                freq[s] = freq.get(s, 0) + 1
            counts_per_alpha[f"A{a+1}"] = {
                "slots": len(syms),
                "unique_tokens": len(freq),
                "top_repeated": sorted(freq.items(), key=lambda x: -x[1])[:5],
            }
        ctx.blackboard.post_message(ctx.round_num, self.name, self.division, "frequency_stats", counts_per_alpha)
        return counts_per_alpha


class CyclePhaseDiagnosticAgent(BaseAgent):
    def run(self, ctx: AgentContext) -> dict[str, Any]:
        # Document mathematical fact: R1=29, R2=31 -> R1+R2=60 (divisible by 4!),
        # so Row 3 starts at A1 under BOTH global cycle and per-row reset.
        payload = {
            "row_lengths": list(ROW_LENGTHS),
            "r1_mod_4": ROW_LENGTHS[0] % 4,
            "r1_plus_r2_mod_4": (ROW_LENGTHS[0] + ROW_LENGTHS[1]) % 4,
            "insight": (
                "Because 29 + 31 = 60 = 0 (mod 4), Row 3 aligns identically to A1 under both "
                "global 4-cycle and per-row reset. Only Row 2 differs in phase."
            ),
        }
        ctx.blackboard.post_message(ctx.round_num, self.name, self.division, "cycle_phase", payload)
        return payload


# =============================================================================
# DIVISION 2: Row-Specific Lexical & Pattern Explorer Agents (12 agents)
# =============================================================================

class RowExplorerAgent(BaseAgent):
    """Specialized explorer for a single row with targeted structural/lexical focus."""

    def __init__(
        self,
        agent_id: str,
        name: str,
        division: str,
        specialty: str,
        row: int,
        forced_substrings: Sequence[tuple[int, str]] = (),
        theme_words: Sequence[str] = (),
        beam_width: int = 18,
        allow_tier2: bool = True,
    ) -> None:
        super().__init__(agent_id, name, division, specialty)
        self.row = row
        self.forced_substrings = tuple(forced_substrings)
        self.theme_words = {canonicalize_text(w) for w in theme_words}
        self.beam_width = beam_width
        self.allow_tier2 = allow_tier2

    def run(self, ctx: AgentContext) -> dict[str, Any]:
        bw = max(6, int(self.beam_width * ctx.budget_scale))
        discovered = 0
        best_disp = ""
        best_sc = -999.0

        targets: list[tuple[int, str] | None] = list(self.forced_substrings) if self.forced_substrings else [None]
        for target in targets:
            results = _row_beam_tiling(
                ctx.kernel,
                ctx.lexicon,
                self.row,
                ctx.kernel.model.base_state,
                ctx.kernel.model.forced_letters,
                beam_width=bw,
                per_span_words=6,
                theme_words=self.theme_words or None,
                forced_substring=target,
                allow_tier2=self.allow_tier2,
                rng=ctx.rng,
            )
            for _raw_sc, _st, _asg, words, displays in results[:bw]:
                txt = "".join(words)
                seg = ctx.lexicon.segment_text(txt, theme_bonus_words=self.theme_words or None)
                tiling = RowTiling(
                    row=self.row,
                    text=txt,
                    words=seg.words,
                    displays=seg.displays,
                    score=seg.score,
                    tier1_ratio=seg.tier1_char_ratio,
                    unknown_chars=seg.unknown_chars,
                    author_agent=self.name,
                    theme=self.specialty,
                )
                ctx.blackboard.add_row_tiling(tiling)
                discovered += 1
                if seg.score > best_sc:
                    best_sc = seg.score
                    best_disp = " ".join(seg.displays)

        stats = {"row": self.row, "tilings_discovered": discovered, "best_score": round(best_sc, 3), "best_preview": best_disp}
        ctx.blackboard.record_agent_stat(self.name, stats)
        return stats


# =============================================================================
# DIVISION 3: 1897 Elgar/Dorabella Thematic Hypothesis Generators (12 agents)
# =============================================================================

class ThematicHypothesisAgent(BaseAgent):
    """Explores full-cryptogram candidates biased toward a distinct 1897 Elgar theme."""

    def __init__(
        self,
        agent_id: str,
        name: str,
        division: str,
        specialty: str,
        theme_words: Sequence[str],
        row_order: tuple[int, int, int] = (3, 2, 1),
    ) -> None:
        super().__init__(agent_id, name, division, specialty)
        self.theme_words = {canonicalize_text(w) for w in theme_words}
        self.row_order = row_order

    def run(self, ctx: AgentContext) -> dict[str, Any]:
        bw = max(6, int(10 * ctx.budget_scale))
        cands = _complete_state_greedily_to_candidate(
            ctx.kernel,
            ctx.lexicon,
            ctx.kernel.model.base_state,
            ctx.kernel.model.forced_letters,
            author_agent=self.name,
            strategy=f"theme:{self.specialty}",
            row_order=self.row_order,
            beam_width=bw,
            theme_words=self.theme_words,
            rng=ctx.rng,
        )
        added = 0
        best_sc = -999.0
        for c in cands:
            ctx.blackboard.add_candidate(c)
            added += 1
            if c.base_score > best_sc:
                best_sc = c.base_score
        stats = {"candidates_generated": added, "best_score": round(best_sc, 3), "theme_vocab_size": len(self.theme_words)}
        ctx.blackboard.record_agent_stat(self.name, stats)
        return stats


# =============================================================================
# DIVISION 4: Cross-Row Joint CSP, Evolutionary & Repair Solvers (8 agents)
# =============================================================================

class CoupledVarFirstCSPAgent(BaseAgent):
    """Dynamically assigns the top coupled variables first, then solves all rows."""

    def run(self, ctx: AgentContext) -> dict[str, Any]:
        # Dynamically pick the two highest-degree exact coupled variables in A2/A3/A4
        exact_multi = [
            cv for cv in ctx.kernel.model.coupled_vars
            if len(cv.positions) >= 2 and "/" not in cv.symbol_token
        ]
        if len(exact_multi) < 2:
            return {"candidates_generated": 0, "best_score": -999.0}

        cv_a, cv_b = exact_multi[0], exact_multi[1]
        common_letters = ["E", "T", "A", "O", "I", "N", "S", "H", "R", "D", "L", "U", "W", "Y", "M", "F"]
        added = 0
        best_sc = -999.0
        trials = max(6, int(10 * ctx.budget_scale))

        for _ in range(trials):
            c_a = ctx.rng.choice(common_letters)
            c_b = ctx.rng.choice(common_letters)
            if cv_a.alphabet_index == cv_b.alphabet_index and c_a == c_b:
                continue
            st = ctx.kernel.model.base_state.clone()
            asg = dict(ctx.kernel.model.forced_letters)
            if not st.bind(cv_a.alphabet_index, cv_a.symbol_token, c_a):
                continue
            if not st.bind(cv_b.alphabet_index, cv_b.symbol_token, c_b):
                continue
            prop = ctx.kernel.propagate(st, ctx.kernel.model.positions, asg)
            if prop is None:
                continue
            cands = _complete_state_greedily_to_candidate(
                ctx.kernel,
                ctx.lexicon,
                st,
                prop,
                author_agent=self.name,
                strategy=f"coupled_csp({cv_a.var_id}={c_a},{cv_b.var_id}={c_b})",
                row_order=(3, 1, 2),
                beam_width=max(5, int(6 * ctx.budget_scale)),
                rng=ctx.rng,
            )
            for c in cands[:3]:
                ctx.blackboard.add_candidate(c)
                added += 1
                if c.base_score > best_sc:
                    best_sc = c.base_score
        stats = {"candidates_generated": added, "best_score": round(best_sc, 3)}
        ctx.blackboard.record_agent_stat(self.name, stats)
        return stats


class RowBridgeSynthesizerAgent(BaseAgent):
    """Seeds from top Blackboard tilings of one anchor row and solves the other two rows."""

    def __init__(
        self,
        agent_id: str,
        name: str,
        division: str,
        specialty: str,
        anchor_row: int,
        remaining_order: tuple[int, int],
    ) -> None:
        super().__init__(agent_id, name, division, specialty)
        self.anchor_row = anchor_row
        self.remaining_order = remaining_order

    def run(self, ctx: AgentContext) -> dict[str, Any]:
        top_tilings = ctx.blackboard.top_row_tilings(self.anchor_row, limit=max(6, int(10 * ctx.budget_scale)))
        offset = ctx.kernel.model.row_offsets[self.anchor_row - 1]
        added = 0
        best_sc = -999.0

        for tiling in top_tilings:
            variants = ctx.kernel.apply_partial_word(
                ctx.kernel.model.base_state,
                ctx.kernel.model.forced_letters,
                offset,
                tiling.text,
                max_variants=2,
            )
            for st, asg in variants:
                cands = _complete_state_greedily_to_candidate(
                    ctx.kernel,
                    ctx.lexicon,
                    st,
                    asg,
                    author_agent=self.name,
                    strategy=f"bridge_R{self.anchor_row}->R{self.remaining_order[0]}->R{self.remaining_order[1]}",
                    row_order=(self.anchor_row, self.remaining_order[0], self.remaining_order[1]),
                    beam_width=max(5, int(7 * ctx.budget_scale)),
                    rng=ctx.rng,
                )
                for c in cands[:3]:
                    ctx.blackboard.add_candidate(c)
                    added += 1
                    if c.base_score > best_sc:
                        best_sc = c.base_score
        stats = {"anchor_row": self.anchor_row, "candidates_generated": added, "best_score": round(best_sc, 3)}
        ctx.blackboard.record_agent_stat(self.name, stats)
        return stats


class MeetInTheMiddleSynthesizerAgent(BaseAgent):
    """Intersects compatible Row1/Row2/Row3 tilings directly from the Blackboard."""

    def run(self, ctx: AgentContext) -> dict[str, Any]:
        r1s = ctx.blackboard.top_row_tilings(1, limit=25)
        r2s = ctx.blackboard.top_row_tilings(2, limit=25)
        r3s = ctx.blackboard.top_row_tilings(3, limit=25)
        found = 0
        best_sc = -999.0
        # Quick exact compatibility test across top pairs (R1, R3), then solve R2
        off1, off3 = ctx.kernel.model.row_offsets[0], ctx.kernel.model.row_offsets[2]
        checked = 0
        for t1 in r1s[:12]:
            v1 = ctx.kernel.apply_partial_word(
                ctx.kernel.model.base_state, ctx.kernel.model.forced_letters, off1, t1.text, max_variants=1
            )
            if not v1:
                continue
            st1, asg1 = v1[0]
            for t3 in r3s[:12]:
                checked += 1
                v13 = ctx.kernel.apply_partial_word(st1, asg1, off3, t3.text, max_variants=1)
                if not v13:
                    continue
                st13, asg13 = v13[0]
                cands = _complete_state_greedily_to_candidate(
                    ctx.kernel,
                    ctx.lexicon,
                    st13,
                    asg13,
                    author_agent=self.name,
                    strategy="meet_in_middle_R1+R3->R2",
                    row_order=(2, 1, 3),
                    beam_width=6,
                    rng=ctx.rng,
                )
                for c in cands[:2]:
                    ctx.blackboard.add_candidate(c)
                    found += 1
                    if c.base_score > best_sc:
                        best_sc = c.base_score
        # Also test direct triple intersection if any exist
        for t1 in r1s[:8]:
            for t2 in r2s[:8]:
                for t3 in r3s[:8]:
                    cand = _evaluate_and_register_rows(ctx, (t1.text, t2.text, t3.text), self.name, "triple_intersect")
                    if cand is not None:
                        found += 1
                        if cand.base_score > best_sc:
                            best_sc = cand.base_score
        stats = {"pairs_checked": checked, "candidates_generated": found, "best_score": round(best_sc, 3)}
        ctx.blackboard.record_agent_stat(self.name, stats)
        return stats


class BijectionSimulatedAnnealingAgent(BaseAgent):
    """Performs bijection-preserving alphabet swaps & symbol reassignments with SA schedule."""

    def run(self, ctx: AgentContext) -> dict[str, Any]:
        seeds = ctx.blackboard.top_candidates(limit=6)
        if not seeds:
            return {"improved": 0}

        row_wrap = ctx.kernel.mode == HypothesisMode.ROW_WRAP_H1
        steps = max(90, int(180 * ctx.budget_scale))
        improved = 0
        best_sc = seeds[0].base_score

        # Fixed locked bindings in base_state that must never be altered
        locked = [set(m.keys()) for m in ctx.kernel.model.base_state.maps]

        for seed in seeds[:4]:
            # Build mutable working maps for A2, A3, A4
            maps = [dict(m) for m in seed.bijection_maps]
            chosen_syms = list(seed.chosen_symbols)
            cur_rows = list(seed.rows)
            cur_sc = seed.base_score
            temp = 1.2

            for step in range(steps):
                temp = max(0.05, 1.2 * (1.0 - step / steps))
                # Pick alphabet A2, A3, or A4
                a = ctx.rng.choice([1, 2, 3])
                mutable_syms = [s for s in maps[a].keys() if s not in locked[a]]
                if not mutable_syms:
                    continue

                trial_maps = [dict(m) for m in maps]
                sym1 = ctx.rng.choice(mutable_syms)
                used_letters = set(trial_maps[a].values())
                free_letters = [ch for ch in CANONICAL_LETTERS if ch not in used_letters]

                if free_letters and ctx.rng.random() < 0.65:
                    # Reassign sym1 to an unused letter in alphabet a
                    new_ch = ctx.rng.choice(free_letters)
                    trial_maps[a][sym1] = new_ch
                elif len(mutable_syms) >= 2:
                    # Swap letters of two mutable symbols in alphabet a
                    sym2 = ctx.rng.choice([s for s in mutable_syms if s != sym1])
                    trial_maps[a][sym1], trial_maps[a][sym2] = trial_maps[a][sym2], trial_maps[a][sym1]
                else:
                    continue

                # Render plaintext from trial_maps + chosen_syms
                chars = []
                valid_quick = True
                for pos, sym in zip(ctx.kernel.model.positions, chosen_syms):
                    ch = trial_maps[pos.alphabet_index].get(sym)
                    if ch is None:
                        valid_quick = False
                        break
                    if pos.allowed_letters is not None and ch not in pos.allowed_letters:
                        valid_quick = False
                        break
                    chars.append(ch)
                if not valid_quick:
                    continue

                r1 = "".join(chars[:29])
                r2 = "".join(chars[29:60])
                r3 = "".join(chars[60:87])
                nxt_sc, _ = ctx.lexicon.score_three_rows((r1, r2, r3), row_wrap=row_wrap)
                delta = nxt_sc - cur_sc
                if delta > 0 or ctx.rng.random() < math.exp(delta / max(temp, 1e-4)):
                    maps = trial_maps
                    cur_rows = [r1, r2, r3]
                    cur_sc = nxt_sc
                    if nxt_sc > seed.base_score + 0.05:
                        cand = _evaluate_and_register_rows(ctx, cur_rows, self.name, "bijection_sa")
                        if cand is not None:
                            improved += 1
                            if cand.base_score > best_sc:
                                best_sc = cand.base_score

        stats = {"improved_candidates": improved, "best_score": round(best_sc, 3)}
        ctx.blackboard.record_agent_stat(self.name, stats)
        return stats


class EvolutionaryAlphabetBreederAgent(BaseAgent):
    """Performs alphabet-level genetic crossover across top bijection-valid parents."""

    def run(self, ctx: AgentContext) -> dict[str, Any]:
        parents = ctx.blackboard.top_candidates(limit=12)
        if len(parents) < 2:
            return {"offspring_valid": 0}

        offspring_valid = 0
        best_sc = parents[0].base_score
        trials = max(24, int(40 * ctx.budget_scale))

        for _ in range(trials):
            p1, p2 = ctx.rng.sample(parents, 2)
            # Crossover by selecting each alphabet A2, A3, A4 from either p1 or p2
            child_maps = [dict(p1.bijection_maps[0])]
            for a in (1, 2, 3):
                src = p1 if ctx.rng.random() < 0.5 else p2
                child_maps.append(dict(src.bijection_maps[a]))

            # Reconstruct plaintext using p1's or p2's chosen symbols where mapped
            chars = []
            ok = True
            for idx, pos in enumerate(ctx.kernel.model.positions):
                a = pos.alphabet_index
                sym_candidates = [p1.chosen_symbols[idx], p2.chosen_symbols[idx]] + list(pos.symbol_options)
                ch = None
                for s in sym_candidates:
                    if s in pos.symbol_options and s in child_maps[a]:
                        candidate_ch = child_maps[a][s]
                        if pos.allowed_letters is None or candidate_ch in pos.allowed_letters:
                            ch = candidate_ch
                            break
                if ch is None:
                    ok = False
                    break
                chars.append(ch)
            if not ok:
                continue

            rows = ("".join(chars[:29]), "".join(chars[29:60]), "".join(chars[60:87]))
            cand = _evaluate_and_register_rows(ctx, rows, self.name, "genetic_alphabet_crossover")
            if cand is not None:
                offspring_valid += 1
                if cand.base_score > best_sc:
                    best_sc = cand.base_score

        stats = {"offspring_valid": offspring_valid, "best_score": round(best_sc, 3)}
        ctx.blackboard.record_agent_stat(self.name, stats)
        return stats


class TabuConflictRepairAgent(BaseAgent):
    """Performs exhaustive 1-symbol greedy hill-climb repair on the top Blackboard candidates."""

    def run(self, ctx: AgentContext) -> dict[str, Any]:
        top = ctx.blackboard.top_candidates(limit=5)
        if not top:
            return {"repairs": 0}

        row_wrap = ctx.kernel.mode == HypothesisMode.ROW_WRAP_H1
        locked = [set(m.keys()) for m in ctx.kernel.model.base_state.maps]
        repairs = 0
        best_sc = top[0].base_score

        for seed in top[:3]:
            maps = [dict(m) for m in seed.bijection_maps]
            chosen_syms = list(seed.chosen_symbols)
            cur_sc = seed.base_score

            # Sweep every mutable symbol in A2, A3, A4 and test EVERY valid reassignment/swap
            for _pass in range(2):
                improved_this_pass = False
                for a in (1, 2, 3):
                    mutable = [s for s in maps[a].keys() if s not in locked[a]]
                    for sym in mutable:
                        best_move = None
                        best_move_sc = cur_sc + 1e-6
                        used = set(maps[a].values())
                        free = [ch for ch in CANONICAL_LETTERS if ch not in used]

                        # Test assigning every free letter
                        for ch in free:
                            trial = [dict(m) for m in maps]
                            trial[a][sym] = ch
                            rows = self._render_fast(ctx.kernel, trial, chosen_syms)
                            if rows is None:
                                continue
                            sc, _ = ctx.lexicon.score_three_rows(rows, row_wrap=row_wrap)
                            if sc > best_move_sc:
                                best_move_sc = sc
                                best_move = (trial, rows)

                        # Test swapping with every other mutable symbol in alphabet a
                        for other in mutable:
                            if other == sym:
                                continue
                            trial = [dict(m) for m in maps]
                            trial[a][sym], trial[a][other] = trial[a][other], trial[a][sym]
                            rows = self._render_fast(ctx.kernel, trial, chosen_syms)
                            if rows is None:
                                continue
                            sc, _ = ctx.lexicon.score_three_rows(rows, row_wrap=row_wrap)
                            if sc > best_move_sc:
                                best_move_sc = sc
                                best_move = (trial, rows)

                        if best_move is not None:
                            maps, rows = best_move
                            cur_sc = best_move_sc
                            improved_this_pass = True
                            cand = _evaluate_and_register_rows(ctx, rows, self.name, "tabu_exact_repair")
                            if cand is not None:
                                repairs += 1
                                if cand.base_score > best_sc:
                                    best_sc = cand.base_score
                if not improved_this_pass:
                    break

        stats = {"repairs_applied": repairs, "best_score": round(best_sc, 3)}
        ctx.blackboard.record_agent_stat(self.name, stats)
        return stats

    def _render_fast(
        self, kernel: CipherKernel, maps: list[dict[str, str]], chosen_syms: Sequence[str]
    ) -> tuple[str, str, str] | None:
        chars = []
        for pos, sym in zip(kernel.model.positions, chosen_syms):
            ch = maps[pos.alphabet_index].get(sym)
            if ch is None:
                return None
            if pos.allowed_letters is not None and ch not in pos.allowed_letters:
                return None
            chars.append(ch)
        return ("".join(chars[:29]), "".join(chars[29:60]), "".join(chars[60:87]))


# =============================================================================
# DIVISION 5: Linguistic, Grammar, Historical & Adversarial Critics (6 agents)
# =============================================================================

class CriticAgent(BaseAgent):
    """Evaluates top candidates along one specialized critical dimension."""

    def __init__(self, agent_id: str, name: str, division: str, specialty: str, dimension: str) -> None:
        super().__init__(agent_id, name, division, specialty)
        self.dimension = dimension

    def run(self, ctx: AgentContext) -> dict[str, Any]:
        cands = ctx.blackboard.top_candidates(limit=60)
        reviewed = 0
        for cand in cands:
            critique = self._evaluate(ctx, cand)
            # Replace previous critique by this critic if re-evaluated
            cand.critiques = [c for c in cand.critiques if c.critic_agent != self.name]
            cand.critiques.append(critique)
            reviewed += 1
        stats = {"dimension": self.dimension, "candidates_reviewed": reviewed}
        ctx.blackboard.record_agent_stat(self.name, stats)
        return stats

    def _evaluate(self, ctx: AgentContext, cand: SwarmCandidate) -> AgentCritique:
        tokens = " ".join(cand.spaced_rows).split()
        unk = sum(1 for t in tokens if t.startswith("["))
        short_junk = sum(1 for t in tokens if len(t.replace("'", "")) <= 2 and t not in {"I", "A", "TO", "IN", "OF", "ON", "AT", "BE", "IS", "IT", "WE", "ME", "MY", "OR", "SO", "NO", "DO", "GO", "AS", "BY", "HE", "IF", "US", "UP", "AM", "AN"})

        if self.dimension == "vocabulary":
            sc = cand.tier1_ratio * 10.0 - unk * 1.4 - short_junk * 0.8
            verdict = "approve" if cand.tier1_ratio >= 0.82 and unk == 0 else ("revise" if cand.tier1_ratio >= 0.62 else "reject")
            notes = f"Tier-1 everyday English char ratio={cand.tier1_ratio:.1%}, unknown_chars={cand.unknown_chars}"
        elif self.dimension == "syntax":
            sc = cand.has_verbs_count * 2.2 + cand.bigram_hits * 1.3 - unk * 0.9
            verdict = "approve" if cand.has_verbs_count >= 2 and cand.bigram_hits >= 2 else ("revise" if cand.has_verbs_count >= 1 else "reject")
            notes = f"Rows with verbs={cand.has_verbs_count}/3, natural bigrams={cand.bigram_hits}"
        elif self.dimension == "boundaries":
            avg_word_len = 87.0 / max(len(tokens), 1)
            sc = (avg_word_len - 2.5) * 3.0 - unk * 1.2
            verdict = "approve" if avg_word_len >= 3.6 and unk <= 1 else ("revise" if avg_word_len >= 2.8 else "reject")
            notes = f"Token count={len(tokens)}, avg word length={avg_word_len:.2f}"
        elif self.dimension == "ngram":
            sc = cand.trigram_fluency * 4.5
            verdict = "approve" if cand.trigram_fluency >= 0.35 else ("revise" if cand.trigram_fluency >= 0.0 else "reject")
            notes = f"English character-trigram fluency={cand.trigram_fluency:.3f}"
        elif self.dimension == "historical":
            from dorabella.dorabella_elgar_context import (
                ELGAR_CONTEXT_WORDS,
                MUSIC_WORDS,
                VICTORIAN_SOCIAL_WORDS,
            )

            period_vocab = ELGAR_CONTEXT_WORDS | MUSIC_WORDS | VICTORIAN_SOCIAL_WORDS
            period_hits = [t for t in tokens if t in period_vocab]
            sc = min(8.0, len(period_hits) * 1.2)
            verdict = "approve" if len(period_hits) >= 4 else ("revise" if len(period_hits) >= 2 else "reject")
            notes = f"1897 Victorian/musical period hits ({len(period_hits)}): {', '.join(period_hits[:8])}"
        else:  # adversarial
            # Skeptic aggressively penalizes unknown characters, Tier-2 crutches, and weak rows
            long_real = sum(1 for t in tokens if not t.startswith("[") and len(t) >= 4)
            sc = long_real * 0.65 + cand.tier1_ratio * 5.0 - cand.unknown_chars * 1.8 - max(0, len(tokens) - 24) * 0.35
            verdict = "approve" if cand.unknown_chars == 0 and cand.tier1_ratio >= 0.85 and long_real >= 9 else ("revise" if cand.tier1_ratio >= 0.65 else "reject")
            notes = f"Skeptic audit: {long_real} words >=4 chars, {cand.unknown_chars} unparsed chars, {len(tokens)} total tokens"

        return AgentCritique(
            critic_agent=self.name,
            dimension=self.dimension,
            score=round(sc, 3),
            verdict=verdict,
            notes=notes,
        )


# =============================================================================
# DIVISION 6: Meta-Coordination, Diversity, Conflict & Stress-Test Agents (6 agents)
# =============================================================================

class BlackboardCuratorAgent(BaseAgent):
    def run(self, ctx: AgentContext) -> dict[str, Any]:
        top = ctx.blackboard.top_candidates(limit=10)
        stats = {
            "total_candidates": len(ctx.blackboard.candidates),
            "r1_tilings": len(ctx.blackboard.row_tilings[1]),
            "r2_tilings": len(ctx.blackboard.row_tilings[2]),
            "r3_tilings": len(ctx.blackboard.row_tilings[3]),
            "best_base_score": round(top[0].base_score, 3) if top else None,
        }
        ctx.blackboard.record_agent_stat(self.name, stats)
        return stats


class DiversityEnforcerAgent(BaseAgent):
    def run(self, ctx: AgentContext) -> dict[str, Any]:
        cands = ctx.blackboard.top_candidates(limit=50)
        r1_prefixes = {c.rows[0][:10] for c in cands}
        r3_prefixes = {c.rows[2][:6] for c in cands}
        stats = {
            "unique_r1_openings_in_top50": len(r1_prefixes),
            "unique_r3_openings_in_top50": len(r3_prefixes),
        }
        ctx.blackboard.record_agent_stat(self.name, stats)
        return stats


class ConflictDiagnosticianAgent(BaseAgent):
    def run(self, ctx: AgentContext) -> dict[str, Any]:
        top = ctx.blackboard.top_candidates(limit=10)
        weak_positions: dict[int, int] = {}
        for c in top:
            # Identify which rows contain unknown tokens "[X]"
            for r_idx, sp in enumerate(c.spaced_rows, start=1):
                unk_cnt = sp.count("[")
                if unk_cnt > 0:
                    weak_positions[r_idx] = weak_positions.get(r_idx, 0) + unk_cnt
        stats = {
            "unparsed_chars_by_row_in_top10": weak_positions,
            "bottlenecks_logged": len(ctx.blackboard.bottlenecks),
        }
        ctx.blackboard.post_message(ctx.round_num, self.name, self.division, "conflict_diagnosis", stats)
        ctx.blackboard.record_agent_stat(self.name, stats)
        return stats


class ConsensusVotingChairAgent(BaseAgent):
    WEIGHTS_OFFLINE = {
        "vocabulary": 0.28,
        "syntax": 0.20,
        "boundaries": 0.14,
        "ngram": 0.12,
        "historical": 0.08,
        "adversarial": 0.18,
    }
    WEIGHTS_WITH_LLM = {
        "llm_semantic": 0.44,
        "vocabulary": 0.16,
        "syntax": 0.12,
        "boundaries": 0.08,
        "ngram": 0.06,
        "historical": 0.04,
        "adversarial": 0.10,
    }

    def run(self, ctx: AgentContext) -> dict[str, Any]:
        cands = ctx.blackboard.top_candidates(limit=60)
        approved = 0
        revised = 0
        rejected = 0
        for cand in cands:
            if not cand.critiques:
                continue
            has_llm = any(cr.dimension == "llm_semantic" for cr in cand.critiques)
            weights = self.WEIGHTS_WITH_LLM if has_llm else self.WEIGHTS_OFFLINE
            weighted = 0.0
            approvals = 0
            rejects = 0
            for cr in cand.critiques:
                w = weights.get(cr.dimension, 0.05)
                weighted += cr.score * w
                if cr.verdict == "approve":
                    approvals += 1
                elif cr.verdict == "reject":
                    rejects += 1
            cand.consensus_score = round(weighted + cand.base_score * 0.20, 4)

            # Hard semantic veto: if a real LLM judged this candidate as word salad (< 2.5 / 10),
            # never let raw vocabulary coverage disguise it as strong.
            if cand.llm_semantic_score is not None and cand.llm_semantic_score < 2.5:
                cand.consensus_verdict = "REJECTED_WORD_SALAD"
                rejected += 1
            elif ctx.llm_client is not None and ctx.llm_client.enabled and cand.llm_semantic_score is None:
                # Penalize unjudged candidates slightly when live LLM tribunal is active so judged finalists rank cleanly
                cand.consensus_score = round(cand.consensus_score - 2.5, 4)
                cand.consensus_verdict = "UNJUDGED_BY_LLM"
                revised += 1
            elif approvals >= 4 and rejects == 0 and (cand.llm_semantic_score is None or cand.llm_semantic_score >= 6.5):
                cand.consensus_verdict = "STRONG_CANDIDATE"
                approved += 1
            elif rejects <= 2 and cand.tier1_ratio >= 0.72:
                cand.consensus_verdict = "PROMISING_REVISE"
                revised += 1
            else:
                cand.consensus_verdict = "REJECTED_LOW_FLUENCY"
                rejected += 1
        stats = {"strong": approved, "promising": revised, "rejected": rejected}
        ctx.blackboard.record_agent_stat(self.name, stats)
        return stats


class HypothesisStressTestAgent(BaseAgent):
    """Records comparative stress-test metrics across hypothesis modes."""

    def run(self, ctx: AgentContext) -> dict[str, Any]:
        top = ctx.blackboard.top_candidates(limit=1, by_consensus=True)
        best = top[0] if top else None
        summary = {
            "mode": ctx.kernel.mode.value,
            "best_consensus_score": best.consensus_score if best else None,
            "best_base_score": round(best.base_score, 3) if best else None,
            "best_tier1_ratio": round(best.tier1_ratio, 3) if best else None,
            "best_unknown_chars": best.unknown_chars if best else None,
            "best_spaced_rows": list(best.spaced_rows) if best else [],
        }
        ctx.blackboard.stress_test_summaries[ctx.kernel.mode.value] = summary
        ctx.blackboard.record_agent_stat(self.name, summary)
        return summary


class ChiefCryptanalystSynthesizerAgent(BaseAgent):
    def run(self, ctx: AgentContext) -> dict[str, Any]:
        top = ctx.blackboard.top_candidates(limit=5, by_consensus=True)
        payload = {
            "mode": ctx.kernel.mode.value,
            "total_agents_participated": len(ctx.blackboard.agent_stats) + 1,
            "top_candidates": [
                {
                    "id": c.candidate_id,
                    "consensus_score": c.consensus_score,
                    "verdict": c.consensus_verdict,
                    "tier1_ratio": round(c.tier1_ratio, 3),
                    "unknown_chars": c.unknown_chars,
                    "spaced_rows": list(c.spaced_rows),
                    "author": c.author_agent,
                }
                for c in top
            ],
        }
        ctx.blackboard.post_message(ctx.round_num, self.name, self.division, "final_synthesis", payload)
        ctx.blackboard.record_agent_stat(self.name, payload)
        return payload


# =============================================================================
# DIVISION 7: Real Semantic LLM Agents (Ollama local / Gemini / offline fallback)
# =============================================================================

class SemanticSentenceArchitectAgent(BaseAgent):
    """Top-down semantic generator: asks the LLM for coherent 1897 English sentences,
    then aligns every bijection-valid multi-word phrase onto the Blackboard and
    expands full candidates anchored on real grammatical English clauses.
    """

    THEMES = (
        "a short friendly Victorian note inviting a friend for a walk, tea, or bicycle ride",
        "a playful 1897 composer's note about a tune, song, melody, or music practice",
        "a brief everyday 1897 English letter about tomorrow, London, weather, or writing soon",
    )

    def run(self, ctx: AgentContext) -> dict[str, Any]:
        if ctx.llm_client is None or not ctx.llm_client.enabled:
            stats = {"mode": "offline_fallback", "phrases_aligned": 0, "candidates_seeded": 0}
            ctx.blackboard.record_agent_stat(self.name, stats)
            return stats

        tpl = ctx.kernel.model.template_rows()
        generated_sentences: list[str] = []

        for theme in self.THEMES:
            prompt = (
                f"Generate 12 short, completely natural, grammatical 1897 British English sentences "
                f"(each 4 to 8 ordinary words, no punctuation, no obscure words) about: {theme}.\n"
                f"Use everyday words only. Return strict JSON: {{\"sentences\": [\"...\", ...]}}"
            )
            data = ctx.llm_client.generate_json(
                prompt,
                system="You are an expert in 1897 Victorian English correspondence. Output valid JSON only.",
                temperature=0.55,
                max_tokens=360,
            )
            if data and isinstance(data.get("sentences"), list):
                for s in data["sentences"]:
                    if isinstance(s, str) and len(s.strip()) >= 8:
                        generated_sentences.append(s.strip())

        # Extract every contiguous 2- to 5-word coherent phrase and align against the exact bijection!
        phrases: dict[str, str] = {}
        for sent in generated_sentences:
            raw_words = [w.upper() for w in sent.replace("'", "").split() if w.isalpha()]
            for i in range(len(raw_words)):
                for span in (2, 3, 4, 5):
                    if i + span > len(raw_words):
                        break
                    chunk = raw_words[i : i + span]
                    canon = canonicalize_text("".join(chunk))
                    if 6 <= len(canon) <= 22:
                        phrases[canon] = " ".join(chunk)

        aligned_hits: list[tuple[int, int, str, str]] = []  # (row, col0, canon, display)
        base_st = ctx.kernel.model.base_state
        base_asg = ctx.kernel.model.forced_letters

        for row_num in (1, 2, 3):
            offset = ctx.kernel.model.row_offsets[row_num - 1]
            row_len = ctx.kernel.model.row_lengths[row_num - 1]
            row_tpl = tpl[row_num - 1]
            for canon, disp in phrases.items():
                plen = len(canon)
                if plen > row_len:
                    continue
                for col0 in range(0, row_len - plen + 1):
                    # Fast template mask check first
                    ok = True
                    anchored_hits = 0
                    for k, ch in enumerate(canon):
                        fixed = row_tpl[col0 + k]
                        if fixed != "_":
                            if fixed != ch:
                                ok = False
                                break
                            anchored_hits += 1
                    if not ok:
                        continue
                    # Prioritize phrases that lock onto at least 2 constrained slots (or long >=9 char phrases)
                    if anchored_hits < 2 and plen < 9:
                        continue
                    variants = ctx.kernel.apply_partial_word(base_st, base_asg, offset + col0, canon, max_variants=1)
                    if variants:
                        ctx.blackboard.add_semantic_phrase_seed(row_num, col0, canon, disp)
                        aligned_hits.append((row_num, col0, canon, disp))

        # Sort longest & most anchored coherent phrases first and complete full 3-row candidates!
        aligned_hits.sort(key=lambda item: len(item[2]), reverse=True)
        seeded_cands = 0
        best_sc = -999.0
        for row_num, col0, canon, disp in aligned_hits[: max(6, int(10 * ctx.budget_scale))]:
            offset = ctx.kernel.model.row_offsets[row_num - 1]
            variants = ctx.kernel.apply_partial_word(base_st, base_asg, offset + col0, canon, max_variants=1)
            if not variants:
                continue
            st, asg = variants[0]
            remaining = tuple([row_num] + [r for r in (3, 2, 1) if r != row_num])
            cands = _complete_state_greedily_to_candidate(
                ctx.kernel,
                ctx.lexicon,
                st,
                asg,
                author_agent=self.name,
                strategy=f"topdown_llm_phrase(R{row_num}C{col0+1}:{disp})",
                row_order=remaining,  # type: ignore[arg-type]
                beam_width=max(5, int(6 * ctx.budget_scale)),
                rng=ctx.rng,
            )
            for c in cands[:2]:
                ctx.blackboard.add_candidate(c)
                seeded_cands += 1
                if c.base_score > best_sc:
                    best_sc = c.base_score

        stats = {
            "mode": "live_llm_topdown",
            "sentences_generated": len(generated_sentences),
            "unique_phrases_tested": len(phrases),
            "bijection_valid_phrases_aligned": len(aligned_hits),
            "sample_aligned_phrases": [f"R{r}C{c+1}: {d}" for r, c, _cn, d in aligned_hits[:8]],
            "candidates_seeded": seeded_cands,
            "best_score": round(best_sc, 3) if seeded_cands else None,
        }
        ctx.blackboard.post_message(ctx.round_num, self.name, self.division, "topdown_semantic_phrases", stats)
        ctx.blackboard.record_agent_stat(self.name, stats)
        return stats


class SemanticPhraseRepairAgent(BaseAgent):
    """Asks the LLM for coherent word/phrase replacements on top candidates,
    then tests bijection-valid realizations via CipherKernel.
    """

    def run(self, ctx: AgentContext) -> dict[str, Any]:
        if ctx.llm_client is None or not ctx.llm_client.enabled:
            stats = {"mode": "offline_fallback", "repairs_found": 0}
            ctx.blackboard.record_agent_stat(self.name, stats)
            return stats

        top = ctx.blackboard.top_candidates(limit=3, by_consensus=True)
        if not top:
            return {"mode": "live_llm", "repairs_found": 0}

        repairs_found = 0
        suggestions_tested = 0
        tpl = ctx.kernel.model.template_rows()

        for cand in top[:2]:
            prompt = (
                "You are helping refine a candidate English plaintext under strict cipher constraints.\n"
                "Current candidate rows:\n"
                + "\n".join(f"  Row {i}: {sr}" for i, sr in enumerate(cand.spaced_rows, start=1))
                + "\nSuggest 10 short, completely natural 2-word or 3-word everyday 1897 English phrases "
                "(e.g. 'COME WITH ME', 'FOR A WALK', 'WRITE TO YOU', 'WISH YOU WELL') that could replace "
                "weak or nonsensical fragments in these rows.\n"
                "Return strict JSON: {\"phrases\": [\"...\", ...]}"
            )
            data = ctx.llm_client.generate_json(
                prompt,
                system="You are an expert English editor. Return valid JSON only.",
                temperature=0.45,
                max_tokens=220,
            )
            if not data or not isinstance(data.get("phrases"), list):
                continue

            for raw_phrase in data["phrases"][:10]:
                if not isinstance(raw_phrase, str):
                    continue
                canon = canonicalize_text(raw_phrase)
                if not (5 <= len(canon) <= 16):
                    continue
                suggestions_tested += 1
                # Try anchoring this coherent phrase in any compatible row position
                for row_num in (1, 2, 3):
                    offset = ctx.kernel.model.row_offsets[row_num - 1]
                    row_tpl = tpl[row_num - 1]
                    row_len = len(row_tpl)
                    for col0 in range(0, row_len - len(canon) + 1):
                        if any(row_tpl[col0 + k] != "_" and row_tpl[col0 + k] != ch for k, ch in enumerate(canon)):
                            continue
                        variants = ctx.kernel.apply_partial_word(
                            ctx.kernel.model.base_state,
                            ctx.kernel.model.forced_letters,
                            offset + col0,
                            canon,
                            max_variants=1,
                        )
                        if not variants:
                            continue
                        st, asg = variants[0]
                        rem = tuple([row_num] + [r for r in (3, 2, 1) if r != row_num])
                        cands = _complete_state_greedily_to_candidate(
                            ctx.kernel,
                            ctx.lexicon,
                            st,
                            asg,
                            author_agent=self.name,
                            strategy=f"llm_repair(R{row_num}C{col0+1}:{raw_phrase.upper()})",
                            row_order=rem,  # type: ignore[arg-type]
                            beam_width=5,
                            rng=ctx.rng,
                        )
                        for nc in cands[:1]:
                            ctx.blackboard.add_candidate(nc)
                            repairs_found += 1
                        break

        stats = {"mode": "live_llm_repair", "suggestions_tested": suggestions_tested, "repairs_found": repairs_found}
        ctx.blackboard.post_message(ctx.round_num, self.name, self.division, "llm_semantic_repair", stats)
        ctx.blackboard.record_agent_stat(self.name, stats)
        return stats


class SemanticCoherenceJudgeAgent(BaseAgent):
    """Real LLM Semantic Tribunal Critic — scores true sentence coherence (0..10)
    and explicitly vetoes word salad so ConsensusVotingChair cannot be fooled by
    disconnected dictionary words.
    """

    def run(self, ctx: AgentContext) -> dict[str, Any]:
        if ctx.llm_client is None or not ctx.llm_client.enabled:
            stats = {"mode": "offline_fallback", "candidates_judged": 0}
            ctx.blackboard.record_agent_stat(self.name, stats)
            return stats

        # Judge top candidates by base_score AND current consensus so every top finalist is audited by the LLM
        limit = max(6, int(10 * ctx.budget_scale))
        pool_map: dict[str, SwarmCandidate] = {}
        for c in ctx.blackboard.top_candidates(limit=limit, by_consensus=False):
            pool_map[c.flat_key] = c
        for c in ctx.blackboard.top_candidates(limit=limit, by_consensus=True):
            pool_map[c.flat_key] = c
        pool = list(pool_map.values())[: limit + 4]
        judged = 0
        scores: list[float] = []

        for cand in pool:
            if cand.llm_semantic_score is not None:
                continue
            rows_block = "\n".join(f"Row {i}: {sr}" for i, sr in enumerate(cand.spaced_rows, start=1))
            prompt = (
                "Evaluate whether this decipherment candidate is GENUINE, MEANINGFUL 1897 English prose "
                "or merely disconnected word salad.\n\n"
                f"{rows_block}\n\n"
                "Strict rubric for coherence_score (0.0 to 10.0):\n"
                "- 0.0 to 2.0: Word salad / random unrelated words / unparsed [X] fragments with no sentence meaning.\n"
                "- 2.5 to 4.5: Mostly nonsense, with only 1 or 2 short plausible English fragments.\n"
                "- 5.0 to 7.0: Partially coherent English clauses with clear grammar and intent.\n"
                "- 7.5 to 10.0: Fluent, grammatical, historically plausible 1897 English message.\n\n"
                "Respond with a JSON object containing three keys: coherence_score (float), "
                "best_phrase (exact quote of the best 2-4 word English fragment from the rows above), "
                "and diagnosis (your specific critique explaining why it makes or fails to make sense)."
            )
            data = ctx.llm_client.generate_json(
                prompt,
                system="You are a strict, skeptical English linguist judging cipher candidates. Never flatter word salad. Output JSON only.",
                temperature=0.05,
                max_tokens=160,
            )
            if not data:
                continue
            try:
                raw_score = float(data.get("coherence_score", 0.0))
            except Exception:
                raw_score = 0.0
            coherence = max(0.0, min(10.0, raw_score))
            best_phrase = str(data.get("best_phrase", "")).strip()[:80]
            diagnosis = str(data.get("diagnosis", "")).strip()[:200]

            cand.llm_semantic_score = round(coherence, 2)
            cand.llm_semantic_notes = f"{diagnosis} (best fragment: {best_phrase})" if best_phrase else diagnosis

            # Map 0..10 to critic score scale (-5..+10) so word salad strongly lowers consensus
            critic_score = round((coherence - 3.0) * 1.45, 3)
            verdict = "approve" if coherence >= 6.5 else ("revise" if coherence >= 3.0 else "reject")
            critique = AgentCritique(
                critic_agent=self.name,
                dimension="llm_semantic",
                score=critic_score,
                verdict=verdict,
                notes=f"LLM coherence={coherence:.1f}/10 — {cand.llm_semantic_notes}",
            )
            cand.critiques = [c for c in cand.critiques if c.critic_agent != self.name]
            cand.critiques.append(critique)
            judged += 1
            scores.append(coherence)

        stats = {
            "mode": "live_llm_judge",
            "candidates_judged": judged,
            "best_coherence_score": max(scores) if scores else None,
            "avg_coherence_score": round(sum(scores) / len(scores), 2) if scores else None,
        }
        ctx.blackboard.post_message(ctx.round_num, self.name, self.division, "llm_semantic_judgments", stats)
        ctx.blackboard.record_agent_stat(self.name, stats)
        return stats


class HistorianFinalVerdictAgent(BaseAgent):
    """Independent final historian & cryptanalyst review of the top consensus finalists."""

    def run(self, ctx: AgentContext) -> dict[str, Any]:
        top = ctx.blackboard.top_candidates(limit=3, by_consensus=True)
        if not top:
            stats = {"mode": "offline_fallback", "note": "no candidates yet"}
            ctx.blackboard.record_agent_stat(self.name, stats)
            return stats

        best = top[0]
        if ctx.llm_client is not None and ctx.llm_client.enabled:
            summary_lines = []
            for idx, c in enumerate(top, start=1):
                sem = f"{c.llm_semantic_score:.1f}/10" if c.llm_semantic_score is not None else "n/a"
                summary_lines.append(
                    f"Candidate #{idx} [{c.candidate_id}] (Tier-1={c.tier1_ratio:.1%}, unk={c.unknown_chars}, LLM={sem}):\n"
                    + "\n".join(f"  R{i}: {sr}" for i, sr in enumerate(c.spaced_rows, start=1))
                )
            prompt = (
                f"Mode: {ctx.kernel.mode.value}. Review these top strictly bijection-valid Dorabella candidates:\n\n"
                + "\n\n".join(summary_lines)
                + "\n\nGive an honest, concise 3-sentence scientific assessment: (1) is any candidate genuine "
                "1897 English yet, (2) which fragments look most promising, and (3) what concrete constraint or "
                "semantic direction should be tested next."
            )
            reply = ctx.llm_client.generate(
                prompt,
                system="You are a rigorous 1897 British historian and cryptanalyst. Be completely honest and concise.",
                temperature=0.2,
                max_tokens=240,
            )
            if reply:
                stats = {"mode": "live_llm_verdict", "assessment": reply[:600]}
                ctx.blackboard.post_message(ctx.round_num, self.name, self.division, "llm_final_verdict", stats)
                ctx.blackboard.record_agent_stat(self.name, stats)
                return stats

        # Deterministic offline fallback
        local_note = (
            f"Top bijection-valid candidate reaches {best.tier1_ratio:.1%} Tier-1 English with "
            f"{best.unknown_chars} unparsed character(s). Run with --llm-provider ollama for live semantic evaluation."
        )
        stats = {"mode": "offline_symbolic_bridge", "assessment": local_note}
        ctx.blackboard.post_message(ctx.round_num, self.name, self.division, "llm_final_verdict", stats)
        ctx.blackboard.record_agent_stat(self.name, stats)
        return stats


# =============================================================================
# Factory: Build all 56 Specialized Agents across 7 Divisions
# =============================================================================

def build_56_agent_roster() -> dict[str, list[BaseAgent]]:
    """Instantiate the full 56-agent organization grouped by Division."""

    div1_structural: list[BaseAgent] = [
        CipherTopologyAgent("A01", "A01_CipherTopologyAnalyst", "Div1_Structural", "Coupled-variable hypergraph mapping"),
        BijectionPropagationAgent("A02", "A02_BijectionPropagationAnalyst", "Div1_Structural", "AC-3 domain reduction & propagation"),
        OrientationDisambiguatorAgent("A03", "A03_OrientationDisambiguator", "Div1_Structural", "Ambiguous symbol orientation catalog"),
        SkeletonAnchorAuditAgent("A04", "A04_SkeletonAnchorAuditor", "Div1_Structural", "Active mask & Alphabet 1 consistency audit"),
        CoupledLockAnalystAgent("A05", "A05_CoupledLockAnalyst", "Div1_Structural", "Cross-row coupled symbol & adjacent lock analysis"),
        CoupledBottleneckProverAgent("A06", "A06_CoupledBottleneckProver", "Div1_Structural", "Dynamic coupled-variable Tier-1 feasibility audit"),
        FrequencyConsistencyAgent("A07", "A07_FrequencyEntropyAnalyst", "Div1_Structural", "Per-alphabet symbol multiplicity audit"),
        CyclePhaseDiagnosticAgent("A08", "A08_CyclePhaseDiagnosticAgent", "Div1_Structural", "Global vs per-row 4-cycle phase math"),
    ]

    div2_row_explorers: list[BaseAgent] = [
        # Row 1 (4 distinct exploration regimes — fully hypothesis-agnostic)
        RowExplorerAgent("A09", "A09_R1_Tier1StrictExplorer", "Div2_RowExplorers", "R1 strict Tier-1 everyday English beam", row=1, beam_width=22, allow_tier2=False),
        RowExplorerAgent("A10", "A10_R1_ActionVerbExplorer", "Div2_RowExplorers", "R1 action/motion & correspondence verbs", row=1, theme_words=["WALK", "TALK", "COME", "PLAY", "SEND", "WRITE", "WISH", "MEET", "LOOK", "HEAR", "KNOW", "THINK"], beam_width=20),
        RowExplorerAgent("A11", "A11_R1_VictorianLetterExplorer", "Div2_RowExplorers", "R1 1897 letter & social vocabulary", row=1, theme_words=["DEAR", "FRIEND", "LETTER", "NOTE", "TODAY", "TOMORROW", "GARDEN", "HOME", "MUSIC", "SONG", "YEARS", "YOURS"], beam_width=20),
        RowExplorerAgent("A12", "A12_R1_BroadBeamExplorer", "Div2_RowExplorers", "R1 broad hybrid Tier-1/Tier-2 beam", row=1, beam_width=24),
        # Row 2 (4 distinct exploration regimes)
        RowExplorerAgent("A13", "A13_R2_Tier1StrictExplorer", "Div2_RowExplorers", "R2 strict Tier-1 everyday English beam", row=2, beam_width=22, allow_tier2=False),
        RowExplorerAgent("A14", "A14_R2_ClauseConnectorExplorer", "Div2_RowExplorers", "R2 clauses, pronouns & temporal bridges", row=2, theme_words=["WHEN", "WHERE", "THERE", "THEIR", "THROUGH", "TOMORROW", "SHALL", "WOULD", "COULD", "WITH", "WISH", "SUCH"], beam_width=20),
        RowExplorerAgent("A15", "A15_R2_MusicAndSocialExplorer", "Div2_RowExplorers", "R2 music & social phrasing", row=2, theme_words=["CHORAL", "CHORD", "MELODY", "LILT", "LYRE", "QUARTET", "KNOW", "KIND", "KEEP", "KEYS", "LARGE", "LORE"], beam_width=20),
        RowExplorerAgent("A16", "A16_R2_BroadBeamExplorer", "Div2_RowExplorers", "R2 broad hybrid Tier-1/Tier-2 beam", row=2, beam_width=24),
        # Row 3 (4 distinct exploration regimes)
        RowExplorerAgent("A17", "A17_R3_Tier1StrictExplorer", "Div2_RowExplorers", "R3 strict Tier-1 everyday English beam", row=3, beam_width=22, allow_tier2=False),
        RowExplorerAgent("A18", "A18_R3_ClosingToneExplorer", "Div2_RowExplorers", "R3 closing correspondence & sentiment", row=3, theme_words=["EVER", "EVEN", "EYES", "WISH", "WITH", "WILL", "WORD", "WARM", "SURE", "TRUE", "YOURS", "SOON"], beam_width=20),
        RowExplorerAgent("A19", "A19_R3_NaturePoeticExplorer", "Div2_RowExplorers", "R3 nature & poetic phrasing", row=3, theme_words=["WIND", "WONDROUS", "SPRIGS", "SONGS", "STRINGS", "ECHO", "SUMMER", "EVENING", "LIGHT", "STAR", "SKY"], beam_width=20),
        RowExplorerAgent("A20", "A20_R3_BroadBeamExplorer", "Div2_RowExplorers", "R3 broad hybrid Tier-1/Tier-2 beam", row=3, beam_width=24),
    ]

    div3_thematic: list[BaseAgent] = [
        ThematicHypothesisAgent("A21", "A21_Theme_MusicAndEnigma", "Div3_Thematic", "music_enigma", ["MUSIC", "SONG", "SONGS", "TUNE", "TUNES", "CHORD", "CHORDS", "CHORAL", "MELODY", "HARMONY", "NOTE", "NOTES", "PLAY", "SING", "SINGS", "VOICE", "KEY", "KEYS", "LILT", "LYRE", "BARS", "SCORE", "THEME", "ENIGMA", "QUARTET", "TEMPO", "WALTZ", "VALSE", "AIR", "ECHO", "ECHOES"], row_order=(1, 2, 3)),
        ThematicHypothesisAgent("A22", "A22_Theme_BicycleAndRoads", "Div3_Thematic", "bicycle_roads", ["BICYCLE", "RIDE", "RODE", "ROAD", "ROADS", "WALK", "WALKS", "LANE", "HILL", "HILLS", "MALVERN", "PATH", "MILE", "MILES", "WHEEL", "BREEZE", "JOURNEY", "TRIP", "OUTING", "FAST", "TURN", "WAY", "WAYS"], row_order=(1, 3, 2)),
        ThematicHypothesisAgent("A23", "A23_Theme_TeaAndVisits", "Div3_Thematic", "tea_visits", ["TEA", "VISIT", "COME", "COMING", "CALL", "DINNER", "TOMORROW", "TODAY", "GARDEN", "HOUSE", "HOME", "WELCOME", "GUEST", "AFTERNOON", "EVENING", "MORNING", "MEET", "STAY", "PLEASE", "INVITE", "FRIEND", "FRIENDS"], row_order=(2, 1, 3)),
        ThematicHypothesisAgent("A24", "A24_Theme_AffectionateFriendship", "Div3_Thematic", "affectionate_note", ["DEAR", "DEAREST", "SWEET", "FOND", "HEART", "SMILE", "SMILES", "JOY", "GLAD", "LOVELY", "CHARM", "CHARMING", "KIND", "MISS", "WISH", "HOPE", "LOVE", "LOVED", "TRULY", "EVER", "YOURS", "EYES", "BLISS"], row_order=(3, 1, 2)),
        ThematicHypothesisAgent("A25", "A25_Theme_PlayfulCipherRiddle", "Div3_Thematic", "playful_riddle", ["CIPHER", "CODE", "RIDDLE", "SECRET", "TRICK", "TRICKING", "SOLVE", "GUESS", "READ", "KEY", "KEYS", "PUZZLE", "FUNNY", "JEST", "JOKE", "LAUGH", "CLEVER", "SIGN", "HIDDEN", "OLD", "VERY", "WORD", "WORDS", "LETTER"], row_order=(1, 2, 3)),
        ThematicHypothesisAgent("A26", "A26_Theme_PetsAndForliHome", "Div3_Thematic", "pets_forli_home", ["MARCO", "DAN", "DOG", "DOGS", "HOUND", "ALICE", "EDWARD", "DORA", "BELLA", "ELGAR", "FORLI", "BIRCHWOOD", "GARDEN", "ROOM", "FIRE", "CHAIR", "HOME", "HOUSE", "EVENING", "NIGHT", "QUIET", "WARM"], row_order=(2, 3, 1)),
        ThematicHypothesisAgent("A27", "A27_Theme_JulySummerNature", "Div3_Thematic", "july_summer_nature", ["JULY", "SUMMER", "SUN", "SUNNY", "WARM", "BRIGHT", "BREEZE", "SKY", "SKIES", "BIRD", "BIRDS", "FLOWER", "FLOWERS", "TREE", "TREES", "RIVER", "MEADOW", "SPRIGS", "ROSE", "ROSES", "EVENING", "DAWN", "DAY", "DAYS", "WIND"], row_order=(3, 2, 1)),
        ThematicHypothesisAgent("A28", "A28_Theme_LettersAndLondonTravel", "Div3_Thematic", "letters_london_travel", ["LETTER", "LETTERS", "NOTE", "NOTES", "WRITE", "WROTE", "SEND", "SENT", "LONDON", "TRAIN", "TOWN", "NEWS", "POST", "LINE", "LINES", "WORD", "WORDS", "REPLY", "ANSWER", "TOMORROW", "WEEK", "SOON", "GO", "GOING"], row_order=(1, 3, 2)),
        ThematicHypothesisAgent("A29", "A29_Theme_VictorianIdioms", "Div3_Thematic", "victorian_idioms", ["PRAY", "ALAS", "INDEED", "TRULY", "SURELY", "ERE", "WHILST", "PERCHANCE", "FAREWELL", "REGARDS", "SINCERE", "SINCERELY", "DELIGHT", "FANCY", "PLEASANT", "CHARMING", "KINDLY", "PARDON", "OBLIGE", "TRUST", "REMAIN"], row_order=(3, 2, 1)),
        ThematicHypothesisAgent("A30", "A30_Theme_LiteraryPoetic", "Div3_Thematic", "literary_poetic", ["DREAM", "DREAMS", "ECHO", "ECHOES", "STAR", "STARS", "SHADOW", "LIGHT", "SPIRIT", "VERSE", "TALE", "FOLKLORE", "LORE", "WONDROUS", "GOLDEN", "SILENCE", "VOICE", "TIME", "YEARS", "PAST", "EVER", "NEVER", "STRANGE", "TRUE"], row_order=(2, 1, 3)),
        ThematicHypothesisAgent("A31", "A31_Theme_PlainEverydayEnglish", "Div3_Thematic", "plain_everyday", ["DO", "YOU", "GO", "TO", "LONDON", "TOMORROW", "WILL", "COME", "SEE", "ME", "HERE", "NOW", "WHEN", "CAN", "WE", "TALK", "WALK", "HAVE", "A", "GOOD", "DAY", "I", "AM", "VERY", "GLAD", "THINK", "KNOW", "TELL", "SAY", "LOOK"], row_order=(1, 2, 3)),
        ThematicHypothesisAgent("A32", "A32_Theme_NaturalContractions", "Div3_Thematic", "natural_contractions", ["IM", "ILL", "IVE", "ID", "YOURE", "YOUVE", "YOULL", "DONT", "CANT", "WONT", "ISNT", "ARENT", "DIDNT", "THATS", "HERES", "THERES", "ITS", "WELL", "WERE", "LETS", "SHANT", "HES", "SHES"], row_order=(3, 1, 2)),
    ]

    div4_joint_solvers: list[BaseAgent] = [
        CoupledVarFirstCSPAgent("A33", "A33_CoupledVarFirstCSP", "Div4_JointSolvers", "Coupled-variable-first global CSP"),
        RowBridgeSynthesizerAgent("A34", "A34_Row3ToRow12Synthesizer", "Div4_JointSolvers", "Tightest-row R3->R2->R1 bridge", anchor_row=3, remaining_order=(2, 1)),
        RowBridgeSynthesizerAgent("A35", "A35_Row1ToRow23Synthesizer", "Div4_JointSolvers", "R1->R2->R3 forward bridge", anchor_row=1, remaining_order=(2, 3)),
        RowBridgeSynthesizerAgent("A36", "A36_Row2ToRow13Synthesizer", "Div4_JointSolvers", "R2->R3->R1 center-out bridge", anchor_row=2, remaining_order=(3, 1)),
        MeetInTheMiddleSynthesizerAgent("A37", "A37_MeetInTheMiddleSynthesizer", "Div4_JointSolvers", "Cross-row bijection tiling intersection"),
        BijectionSimulatedAnnealingAgent("A38", "A38_BijectionSimulatedAnnealing", "Div4_JointSolvers", "Bijection-preserving SA alphabet optimizer"),
        EvolutionaryAlphabetBreederAgent("A39", "A39_EvolutionaryAlphabetBreeder", "Div4_JointSolvers", "Genetic crossover of valid A2/A3/A4 alphabets"),
        TabuConflictRepairAgent("A40", "A40_TabuConflictRepairAgent", "Div4_JointSolvers", "Exhaustive 1-symbol hill-climb repair"),
    ]

    div5_critics: list[BaseAgent] = [
        CriticAgent("A41", "A41_CommonVocabularyAuditor", "Div5_Critics", "Everyday Tier-1 English ratio auditor", "vocabulary"),
        CriticAgent("A42", "A42_SyntaxClauseCritic", "Div5_Critics", "Verb & English bigram clause critic", "syntax"),
        CriticAgent("A43", "A43_WordBoundaryCritic", "Div5_Critics", "Word-length & segmentation cleanliness critic", "boundaries"),
        CriticAgent("A44", "A44_EnglishNgramFluencyCritic", "Div5_Critics", "Character trigram & phonotactic critic", "ngram"),
        CriticAgent("A45", "A45_VictorianHistorianCritic", "Div5_Critics", "1897 Elgar & Dora Penny context critic", "historical"),
        CriticAgent("A46", "A46_AdversarialSkepticCritic", "Div5_Critics", "Adversarial falsification & noise critic", "adversarial"),
    ]

    div6_meta: list[BaseAgent] = [
        BlackboardCuratorAgent("A47", "A47_BlackboardCurator", "Div6_Meta", "Blackboard indexing & summary curation"),
        DiversityEnforcerAgent("A48", "A48_DiversityEnforcer", "Div6_Meta", "Beam diversity & anti-collapse monitor"),
        ConflictDiagnosticianAgent("A49", "A49_ConflictDiagnostician", "Div6_Meta", "Cross-row collision & unparsed char diagnostician"),
        ConsensusVotingChairAgent("A50", "A50_ConsensusVotingChair", "Div6_Meta", "Weighted multi-critic consensus voting with LLM semantic veto"),
        HypothesisStressTestAgent("A51", "A51_HypothesisStressTester", "Div6_Meta", "Comparative H0/H1/H2/H3 stress-test monitor"),
        ChiefCryptanalystSynthesizerAgent("A52", "A52_ChiefCryptanalystSynthesizer", "Div6_Meta", "Final dossier & evidence synthesis"),
    ]

    div7_llm_semantic: list[BaseAgent] = [
        SemanticSentenceArchitectAgent("A53", "A53_SemanticSentenceArchitect", "Div7_LLMSemantic", "Top-down LLM 1897 sentence & phrase alignment"),
        SemanticPhraseRepairAgent("A54", "A54_SemanticPhraseRepair", "Div7_LLMSemantic", "LLM-guided semantic phrase repair under bijection"),
        SemanticCoherenceJudgeAgent("A55", "A55_SemanticCoherenceJudge", "Div7_LLMSemantic", "Real LLM sentence coherence tribunal & word-salad veto"),
        HistorianFinalVerdictAgent("A56", "A56_HistorianFinalVerdict", "Div7_LLMSemantic", "Independent 1897 historian & cryptanalyst verdict"),
    ]

    return {
        "Div1_Structural": div1_structural,
        "Div2_RowExplorers": div2_row_explorers,
        "Div3_Thematic": div3_thematic,
        "Div4_JointSolvers": div4_joint_solvers,
        "Div5_Critics": div5_critics,
        "Div6_Meta": div6_meta,
        "Div7_LLMBridge": div7_llm_semantic,
    }
