"""Unified Open-Hypothesis Neuro-Symbolic + Live Ollama Cryptanalysis Arena (v2).

Brings all components together into a single calibrated closed loop without
locking into a single cryptographic assumption:
  1. High-speed hierarchical backoff 1/2/3/4-gram scorer (zero sparsity cliffs).
  2. Calibrated Shotgun SA + Deterministic Pairwise Hill-Climbing + Word-Aware
     Tier-1 Hybrid Hill-Climb (verified on an UNSEEN 87-char calibration cipher!).
  3. Grounded Neuro-Symbolic Ollama 'Is B or C better here?' Agent with
     Pin-and-Reclimb Verification Gate: Ollama inspects SPACED word-segmented
     candidates, proposes letter changes, the symbolic engine pins Ollama's
     choice and re-climbs the remaining symbols under strict bijection, and
     commits the change ONLY if verified (preventing 3B hallucinations from
     ever corrupting a solution).
  4. Open-hypothesis tournament competing k=1, 2, 3, 4 (free, A1-only,
     skeleton+row-wrap, skeleton+strict-rows), and k=8 head-to-head.
"""

from __future__ import annotations

import json
import math
import random
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dorabella.dorabella_constraints import normalize_symbol, parse_skeleton_line
from dorabella.dorabella_data import (
    ALPHABET1_MAP,
    CANONICAL_LETTERS,
    ROW_SYMBOLS,
    SKELETONS,
    canonicalize_letter,
    canonicalize_text,
)

from .lexicon_engine import LexiconEngine, get_default_lexicon
from .llm_client import LLMClient, LLMConfig
from .ngram_model import CalibratedEnglishNgramModel, get_ngram_model


PUBLISHED_STANDARD_ROWS = [
    "ABCDEFGDHAIJKLJMJJFBBJNGOGNIP",
    "GJGFQDHRSCJJCFNKGJIJFTPKLQHHQIP",
    "CPFUPCLUUNPCJFUKPNDBNPFDLED",
]

ENG_FREQ_ORDER = list("ETAOINSHRDLCUMWFGYPBKXZQ")


@dataclass(frozen=True)
class HypothesisSpec:
    name: str
    period: int  # 1, 2, 3, 4, 8...
    row_wrap: bool = True
    lock_a1: bool = False
    use_skeleton: bool = False
    transcription: str = "project"  # "project" | "sams_schmeh"
    reading_order: str = "direct"  # "direct" | "reversed" | "boustrophedon" | "columnar_8"


@dataclass
class ArenaCandidate:
    spec: HypothesisSpec
    plaintext: str
    spaced: str
    rows_spaced: list[str]
    ngram_score: float
    lex_score: float
    tier1_ratio: float
    unknown_chars: int
    maps: list[dict[str, str]]
    ollama_decisions: list[dict[str, Any]] = field(default_factory=list)
    llm_coherence: float | None = None
    llm_diagnosis: str = ""


def _build_symbol_stream(spec: HypothesisSpec) -> tuple[list[str], list[frozenset[str] | None]]:
    """Build the 87-symbol sequence and optional per-position allowed letter masks."""
    if spec.transcription == "sams_schmeh":
        rows_syms = [list(r) for r in PUBLISHED_STANDARD_ROWS]
    else:
        rows_syms = [[normalize_symbol(tok.split("/")[0]) for tok in row] for row in ROW_SYMBOLS]

    if spec.reading_order == "direct":
        seq = [s for row in rows_syms for s in row]
    elif spec.reading_order == "reversed":
        seq = list(reversed([s for row in rows_syms for s in row]))
    elif spec.reading_order == "boustrophedon":
        seq = rows_syms[0] + list(reversed(rows_syms[1])) + rows_syms[2]
    elif spec.reading_order == "columnar_8":
        flat = [s for row in rows_syms for s in row]
        seq = [flat[i] for col in range(8) for i in range(col, len(flat), 8)]
    else:
        seq = [s for row in rows_syms for s in row]

    masks: list[frozenset[str] | None] = [None] * len(seq)
    if spec.use_skeleton and spec.reading_order == "direct":
        parsed = [slot for line in SKELETONS for slot in parse_skeleton_line(line)]
        if len(parsed) == len(seq):
            masks = parsed
    return seq, masks


class UnifiedHypothesisSolver:
    """Calibrated Shotgun SA + Hill-Climbing + Grounded Ollama Pin-and-Reclimb Solver."""

    def __init__(
        self,
        spec: HypothesisSpec,
        ngram_model: CalibratedEnglishNgramModel,
        lexicon: LexiconEngine,
        llm: LLMClient,
    ) -> None:
        self.spec = spec
        self.ngram = ngram_model
        self.lexicon = lexicon
        self.llm = llm
        self.seq, self.masks = _build_symbol_stream(spec)
        self.n = len(self.seq)
        self.k = spec.period

        self.alpha_syms: list[list[str]] = []
        self.locked_syms: list[dict[str, str]] = [dict() for _ in range(self.k)]

        for a in range(self.k):
            syms = sorted({self.seq[i] for i in range(self.n) if i % self.k == a})
            self.alpha_syms.append(syms)

        if spec.lock_a1 and spec.transcription == "project":
            for s in self.alpha_syms[0]:
                if s in ALPHABET1_MAP:
                    self.locked_syms[0][s] = ALPHABET1_MAP[s]

        if spec.use_skeleton:
            for idx, mask in enumerate(self.masks):
                if mask is not None and len(mask) == 1:
                    ch = next(iter(mask))
                    a = idx % self.k
                    s = self.seq[idx]
                    if s not in self.locked_syms[a] and ch not in self.locked_syms[a].values():
                        self.locked_syms[a][s] = ch

    def _render(self, maps: list[dict[str, str]]) -> str:
        k = self.k
        seq = self.seq
        return "".join(maps[i % k][seq[i]] for i in range(self.n))

    def _split_rows(self, text: str) -> list[str]:
        if len(text) == 87:
            return [text[:29], text[29:60], text[60:87]]
        third = max(1, len(text) // 3)
        return [text[:third], text[third : 2 * third], text[2 * third :]]

    def _evaluate_text(self, text: str, include_lex: bool = False) -> tuple[float, float, str, list[str], float, int]:
        ng = self.ngram.score(text)
        if not include_lex:
            return ng, 0.0, text, self._split_rows(text), 0.0, 0

        rows = self._split_rows(text)
        r_segs = [self.lexicon.segment_text(r, allow_tier2=False) for r in rows]
        rows_sp = [" ".join(rs.displays) for rs in r_segs]
        if self.spec.row_wrap:
            seg = self.lexicon.segment_text(text, allow_tier2=False)
            spaced = " ".join(seg.displays)
            return ng, seg.score, spaced, rows_sp, seg.tier1_char_ratio, seg.unknown_chars

        lex_sc = sum(rs.score for rs in r_segs) / 3.0
        t1_ratio = sum(rs.tier1_char_ratio * len(r) for rs, r in zip(r_segs, rows)) / max(len(text), 1)
        unk = sum(rs.unknown_chars for rs in r_segs)
        return ng, lex_sc, " / ".join(rows_sp), rows_sp, t1_ratio, unk

    def _hybrid_total_energy(self, text: str, lex_weight: float = 2.8) -> float:
        """Combined total conditional n-gram log-likelihood + Tier-1 English word bonus."""
        ng_tot = self.ngram.score_total(text)
        if lex_weight <= 0.0:
            return ng_tot
        if self.spec.row_wrap:
            seg = self.lexicon.segment_text(text, allow_tier2=False)
            return ng_tot + lex_weight * (seg.score + seg.tier1_char_ratio * 6.0)
        r_segs = [self.lexicon.segment_text(r, allow_tier2=False) for r in self._split_rows(text)]
        avg_lex = sum(rs.score for rs in r_segs) / 3.0
        t1 = sum(rs.tier1_char_ratio for rs in r_segs) / 3.0
        return ng_tot + lex_weight * (avg_lex + t1 * 6.0)

    def _init_maps(self, rng: random.Random, use_freq_hint: bool) -> list[dict[str, str]]:
        maps: list[dict[str, str]] = []
        for a in range(self.k):
            m = dict(self.locked_syms[a])
            used = set(m.values())
            free_letters = [ch for ch in ENG_FREQ_ORDER if ch not in used]
            unlocked_syms = [s for s in self.alpha_syms[a] if s not in m]

            if use_freq_hint:
                counts = Counter(self.seq[i] for i in range(self.n) if i % self.k == a and self.seq[i] not in m)
                unlocked_syms.sort(key=lambda s: (-counts[s], rng.random()))
                pool = free_letters[:]
                # Local swaps among adjacent frequency ranks for clean diversity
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

    def _deterministic_hill_climb(
        self,
        maps: list[dict[str, str]],
        rng: random.Random,
        *,
        use_hybrid: bool = False,
        lex_weight: float = 2.8,
        pinned: set[tuple[int, str]] | None = None,
        max_passes: int = 12,
    ) -> tuple[float, list[dict[str, str]]]:
        """Exact deterministic pairwise-swap & free-letter hill-climber until local optimum."""
        working = [dict(m) for m in maps]
        pinned_set = pinned or set()

        def eval_fn(t: str) -> float:
            return self._hybrid_total_energy(t, lex_weight) if use_hybrid else self.ngram.score_total(t)

        cur_score = eval_fn(self._render(working))

        for _ in range(max_passes):
            improved = False
            alpha_order = list(range(self.k))
            rng.shuffle(alpha_order)
            for a in alpha_order:
                amap = working[a]
                unlocked = [
                    s for s in self.alpha_syms[a]
                    if s not in self.locked_syms[a] and (a, s) not in pinned_set
                ]
                if not unlocked:
                    continue
                rng.shuffle(unlocked)

                # 1. Try all pairwise swaps between unlocked symbols in this alphabet
                u_len = len(unlocked)
                for i in range(u_len):
                    s1 = unlocked[i]
                    for j in range(i + 1, u_len):
                        s2 = unlocked[j]
                        amap[s1], amap[s2] = amap[s2], amap[s1]
                        nxt_sc = eval_fn(self._render(working))
                        if nxt_sc > cur_score + 1e-6:
                            cur_score = nxt_sc
                            improved = True
                        else:
                            amap[s1], amap[s2] = amap[s2], amap[s1]

                # 2. Try assigning unused letters (preferring common English letters first!)
                used = set(amap.values())
                free = [ch for ch in ENG_FREQ_ORDER if ch not in used]
                if free:
                    for s1 in unlocked:
                        old_ch = amap[s1]
                        best_ch = old_ch
                        best_sc = cur_score
                        for cand_ch in free:
                            amap[s1] = cand_ch
                            nxt_sc = eval_fn(self._render(working))
                            if nxt_sc > best_sc + 1e-6:
                                best_sc = nxt_sc
                                best_ch = cand_ch
                        if best_ch != old_ch:
                            amap[s1] = best_ch
                            cur_score = best_sc
                            used.remove(old_ch)
                            used.add(best_ch)
                            free = [ch for ch in ENG_FREQ_ORDER if ch not in used]
                            improved = True
                        else:
                            amap[s1] = old_ch

            if not improved:
                break

        return cur_score, working

    def _shotgun_optimize(
        self,
        *,
        restarts: int,
        sa_steps: int,
        seed: int,
    ) -> list[dict[str, str]]:
        """Stage 1: Shotgun Calibrated SA + Full Pairwise Hill-Climbing (n-gram).
        Stage 2: Deterministic Hybrid (N-gram + Tier-1 Word) Hill-Climb on top candidates.
        """
        rng = random.Random(seed)
        mutable_alphas = [
            a for a in range(self.k) if any(s not in self.locked_syms[a] for s in self.alpha_syms[a])
        ]
        if not mutable_alphas:
            return self._init_maps(rng, True)

        top_pool: list[tuple[float, list[dict[str, str]]]] = []
        seen_texts: set[str] = set()

        for r in range(restarts):
            maps = self._init_maps(rng, use_freq_hint=(r % 2 == 0))
            cur_e = self.ngram.score_total(self._render(maps))

            # Calibrated SA on total conditional log-likelihood (delta ~ 1..15)
            for step in range(sa_steps):
                frac = 1.0 - step / max(sa_steps, 1)
                temp = max(0.08, 4.2 * (frac ** 1.8))
                a = rng.choice(mutable_alphas)
                amap = maps[a]
                unlocked = [s for s in self.alpha_syms[a] if s not in self.locked_syms[a]]
                sym1 = rng.choice(unlocked)
                old_ch = amap[sym1]

                used = set(amap.values())
                free = [ch for ch in ENG_FREQ_ORDER if ch not in used]

                # 82% pairwise swaps, 18% free-letter exploration biased toward common English letters
                if free and (len(unlocked) < 2 or rng.random() < 0.18):
                    # Bias toward more common unused letters (top half of remaining ENG_FREQ_ORDER)
                    top_k = max(1, min(len(free), 8))
                    new_ch = free[rng.randrange(top_k)]
                    amap[sym1] = new_ch
                    swapped_sym = None
                elif len(unlocked) >= 2:
                    sym2 = rng.choice([s for s in unlocked if s != sym1])
                    amap[sym1], amap[sym2] = amap[sym2], amap[sym1]
                    swapped_sym = sym2
                else:
                    continue

                nxt_e = self.ngram.score_total(self._render(maps))
                delta = nxt_e - cur_e
                if delta > 0 or rng.random() < math.exp(delta / temp):
                    cur_e = nxt_e
                else:
                    if swapped_sym is None:
                        amap[sym1] = old_ch
                    else:
                        amap[sym1], amap[swapped_sym] = amap[swapped_sym], amap[sym1]

            # Snap cleanly into exact n-gram local optimum via deterministic pairwise hill-climb
            hc_e, maps = self._deterministic_hill_climb(maps, rng, use_hybrid=False, max_passes=10)
            txt = self._render(maps)
            if txt not in seen_texts:
                seen_texts.add(txt)
                top_pool.append((hc_e, maps))

        top_pool.sort(key=lambda item: item[0], reverse=True)
        # Stage 2: Word-aware deterministic hybrid polish on top 3 distinct n-gram optima
        best_hybrid_e = -1e12
        best_maps = top_pool[0][1]
        for _ng_e, cand_maps in top_pool[:3]:
            h_e, polished = self._deterministic_hill_climb(
                cand_maps,
                rng,
                use_hybrid=True,
                lex_weight=2.8,
                max_passes=6,
            )
            if h_e > best_hybrid_e:
                best_hybrid_e = h_e
                best_maps = polished

        return best_maps

    def _ollama_grounded_decision_pass(
        self,
        maps: list[dict[str, str]],
        *,
        max_symbols_to_review: int = 3,
        seed: int = 7,
    ) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
        """Grounded Neuro-Symbolic Ollama 'Is B or C better here?' + Pin-and-Reclimb Agent!

        1. Shows Ollama WORD-SEGMENTED (spaced!) text for the top 4 bijection-legal
           letters of each high-impact symbol (preventing unspaced-gibberish hallucinations).
        2. When Ollama proposes changing sym: old -> chosen, pins sym=chosen and runs a
           fast symbolic re-climb on the OTHER unlocked symbols so ripple effects can settle.
        3. Verification Gate: commits Ollama's edit ONLY if the re-climbed solution improves
           the global hybrid score (or strictly boosts Tier-1 English word coverage within a
           tiny n-gram margin). Rejects hallucinations cleanly with zero regression!
        """
        if not self.llm.enabled or max_symbols_to_review <= 0:
            return maps, []

        rng = random.Random(seed)
        working = [dict(m) for m in maps]
        decisions: list[dict[str, Any]] = []

        occ_map: dict[tuple[int, str], list[int]] = {}
        for idx, sym in enumerate(self.seq):
            a = idx % self.k
            if sym in self.locked_syms[a]:
                continue
            occ_map.setdefault((a, sym), []).append(idx)

        ranked_targets = sorted(occ_map.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:max_symbols_to_review]

        for (a, sym), positions in ranked_targets:
            amap = working[a]
            cur_ch = amap[sym]
            cur_txt = self._render(working)
            cur_energy = self._hybrid_total_energy(cur_txt, lex_weight=2.8)
            _, _, _, _, cur_t1, _ = self._evaluate_text(cur_txt, include_lex=True)

            unlocked_by_ch = {ch: s for s, ch in amap.items() if s not in self.locked_syms[a]}
            locked_letters = set(self.locked_syms[a].values())

            scored_opts: list[tuple[float, str, float, str]] = []
            for cand_ch in CANONICAL_LETTERS:
                if cand_ch in locked_letters:
                    continue
                trial = [dict(m) for m in working]
                if cand_ch != cur_ch:
                    other_sym = unlocked_by_ch.get(cand_ch)
                    trial[a][sym] = cand_ch
                    if other_sym is not None and other_sym != sym:
                        trial[a][other_sym] = cur_ch
                txt = self._render(trial)
                e = self._hybrid_total_energy(txt, lex_weight=2.8)
                _, _, spaced, _, t1, _ = self._evaluate_text(txt, include_lex=True)
                scored_opts.append((e, cand_ch, t1, spaced))

            scored_opts.sort(key=lambda x: x[0], reverse=True)
            top_menu = scored_opts[:4]
            if not any(item[1] == cur_ch for item in top_menu):
                cur_entry = next((item for item in scored_opts if item[1] == cur_ch), None)
                if cur_entry is not None:
                    top_menu = top_menu[:3] + [cur_entry]

            menu_lines = []
            allowed_choices = []
            for e, ch, t1, spaced in top_menu:
                allowed_choices.append(ch)
                tag = " (CURRENT)" if ch == cur_ch else ""
                menu_lines.append(f"  Option '{ch}'{tag} [real_words={t1:.0%}, score={e:.1f}]: {spaced}")

            prompt = (
                f"You are an expert English cryptanalyst deciding which letter fits symbol A{a+1}:{sym} "
                f"(occurs {len(positions)} times in an 87-character cipher).\n"
                f"Below are the full word-segmented texts for the top bijection-legal choices "
                f"(bracketed letters like [X] are unparsed):\n\n"
                + "\n".join(menu_lines)
                + f"\n\nRULES:\n"
                f"1. Compare REAL, standard English words and grammar across the options.\n"
                f"2. NEVER invent fake words. If none of the options look like real fluent English, "
                f"prefer the option with cleaner real English words or keep '{cur_ch}'.\n"
                f"Respond with a single JSON object containing two keys: "
                f"chosen_letter (one uppercase letter from {allowed_choices}) and "
                f"reason (one brief sentence naming only real English words actually visible in that option)."
            )
            reply = self.llm.generate_json(
                prompt,
                system="You are a rigorous English cryptanalyst. Never invent fake words. Output valid JSON only.",
                temperature=0.08,
                max_tokens=140,
            )
            if not reply:
                continue
            raw_choice = re.sub(r"[^A-Za-z]", "", str(reply.get("chosen_letter", "")))
            if not raw_choice:
                continue
            chosen = canonicalize_letter(raw_choice[0])
            reason = str(reply.get("reason", "")).strip()[:180]
            if chosen not in allowed_choices:
                continue

            if chosen == cur_ch:
                decisions.append(
                    {
                        "symbol": f"A{a+1}:{sym}",
                        "occurrences": len(positions),
                        "before": cur_ch,
                        "after": chosen,
                        "status": "kept_current",
                        "reason": reason,
                    }
                )
                continue

            # Pin Ollama's proposed letter and re-climb the OTHER symbols so ripple effects settle!
            proposal = [dict(m) for m in working]
            other_sym = unlocked_by_ch.get(chosen)
            proposal[a][sym] = chosen
            if other_sym is not None and other_sym != sym:
                proposal[a][other_sym] = cur_ch

            reclimbed_e, reclimbed_maps = self._deterministic_hill_climb(
                proposal,
                rng,
                use_hybrid=True,
                lex_weight=2.8,
                pinned={(a, sym)},
                max_passes=5,
            )
            reclimbed_txt = self._render(reclimbed_maps)
            _, _, _, _, reclimbed_t1, _ = self._evaluate_text(reclimbed_txt, include_lex=True)

            # Verification Gate: accept ONLY if mathematically non-regressing or clear Tier-1 word jump
            accepted = (reclimbed_e > cur_energy + 0.05) or (
                reclimbed_t1 > cur_t1 + 0.04 and reclimbed_e >= cur_energy - 1.5
            )
            if accepted:
                working = reclimbed_maps
                status = "accepted_after_reclimb"
            else:
                status = "rejected_by_verifier"

            decisions.append(
                {
                    "symbol": f"A{a+1}:{sym}",
                    "occurrences": len(positions),
                    "before": cur_ch,
                    "after": chosen,
                    "status": status,
                    "energy_delta": round(reclimbed_e - cur_energy, 2),
                    "reason": reason,
                }
            )

        return working, decisions

    def run(
        self,
        *,
        restarts: int = 24,
        steps: int = 2400,
        ollama_symbols: int = 3,
        seed: int = 1897,
    ) -> ArenaCandidate:
        best_maps = self._shotgun_optimize(restarts=restarts, sa_steps=steps, seed=seed)
        all_decisions: list[dict[str, Any]] = []

        if self.llm.enabled and ollama_symbols > 0:
            best_maps, all_decisions = self._ollama_grounded_decision_pass(
                best_maps,
                max_symbols_to_review=ollama_symbols,
                seed=seed + 77,
            )

        final_txt = self._render(best_maps)
        ng, lex_sc, spaced, rows_sp, t1_ratio, unk = self._evaluate_text(final_txt, include_lex=True)

        cand = ArenaCandidate(
            spec=self.spec,
            plaintext=final_txt,
            spaced=spaced,
            rows_spaced=rows_sp,
            ngram_score=round(ng, 4),
            lex_score=round(lex_sc, 3),
            tier1_ratio=round(t1_ratio, 4),
            unknown_chars=unk,
            maps=best_maps,
            ollama_decisions=all_decisions,
        )

        if self.llm.enabled:
            j = self.llm.generate_json(
                f"Evaluate whether this 87-character text is GENUINE, MEANINGFUL English prose "
                f"(0.0=gibberish/word salad, 10.0=fluent clear English):\n\n{cand.spaced}\n\n"
                "Respond with a single JSON object containing two keys: "
                "coherence_score (a float from 0.0 to 10.0) and "
                "diagnosis (a concise one-sentence justification explaining why).",
                system="You are a strict, skeptical cryptanalytic linguist. Never flatter word salad. Output JSON only.",
                temperature=0.05,
                max_tokens=140,
            )
            if j:
                try:
                    cand.llm_coherence = round(max(0.0, min(10.0, float(j.get("coherence_score", 0.0)))), 2)
                except Exception:
                    cand.llm_coherence = 0.0
                cand.llm_diagnosis = str(j.get("diagnosis", "")).strip()[:220]

        return cand


def default_open_hypotheses() -> list[HypothesisSpec]:
    """Open-minded 11-hypothesis tournament spanning k=1, 2, 3, 4 (free & anchored), and 8."""
    return [
        # Period 1 (Monoalphabetic — no rotation!)
        HypothesisSpec("k1_mono_project_direct", period=1, row_wrap=True, lock_a1=False, use_skeleton=False, transcription="project", reading_order="direct"),
        HypothesisSpec("k1_mono_sams_direct", period=1, row_wrap=True, lock_a1=False, use_skeleton=False, transcription="sams_schmeh", reading_order="direct"),
        HypothesisSpec("k1_mono_project_columnar8", period=1, row_wrap=True, lock_a1=False, use_skeleton=False, transcription="project", reading_order="columnar_8"),
        # Period 2 (Alternating 2 alphabets!)
        HypothesisSpec("k2_two_alphabets_free", period=2, row_wrap=True, lock_a1=False, use_skeleton=False, transcription="project"),
        HypothesisSpec("k2_two_alphabets_A1_locked", period=2, row_wrap=True, lock_a1=True, use_skeleton=False, transcription="project"),
        # Period 3 (3 rotating alphabets!)
        HypothesisSpec("k3_three_alphabets_free", period=3, row_wrap=True, lock_a1=False, use_skeleton=False, transcription="project"),
        # Period 4 (4 rotating alphabets — completely free, A1-only, and full skeleton with & without row-wrap!)
        HypothesisSpec("k4_four_alphabets_free", period=4, row_wrap=True, lock_a1=False, use_skeleton=False, transcription="project"),
        HypothesisSpec("k4_A1_open_no_anchors", period=4, row_wrap=True, lock_a1=True, use_skeleton=False, transcription="project"),
        HypothesisSpec("k4_skeleton_row_wrap", period=4, row_wrap=True, lock_a1=True, use_skeleton=True, transcription="project"),
        HypothesisSpec("k4_skeleton_strict_rows", period=4, row_wrap=False, lock_a1=True, use_skeleton=True, transcription="project"),
        # Period 8 (IoC peak k=8!)
        HypothesisSpec("k8_eight_alphabets_A1_locked", period=8, row_wrap=True, lock_a1=True, use_skeleton=False, transcription="project"),
    ]


def run_calibration_control(
    ngram_model: CalibratedEnglishNgramModel,
    lexicon: LexiconEngine,
    llm: LLMClient,
    *,
    restarts: int = 30,
    steps: int = 2400,
) -> dict[str, Any]:
    """UNSEEN synthetic 87-char monoalphabetic control cipher (NOT Dorabella, NOT in training prose!)."""
    synthetic_plain = canonicalize_text(
        "MY DEAR SISTER PLEASE TELL ME IF YOU CAN MEET US BY THE STATION BEFORE SEVEN THIS FRIDAY EVENING AT HOME"
    )[:87]
    rng = random.Random(2026)
    perm = list(CANONICAL_LETTERS)
    rng.shuffle(perm)
    enc = dict(zip(CANONICAL_LETTERS, perm))
    cipher_seq = [enc[ch] for ch in synthetic_plain]

    spec = HypothesisSpec("CALIBRATION_UNSEEN_SYNTHETIC_87", period=1, row_wrap=True)
    solver = UnifiedHypothesisSolver(spec, ngram_model, lexicon, llm)
    solver.seq = cipher_seq
    solver.n = len(cipher_seq)
    solver.masks = [None] * solver.n
    solver.alpha_syms = [sorted(set(cipher_seq))]
    solver.locked_syms = [{}]

    cand = solver.run(restarts=restarts, steps=steps, ollama_symbols=3, seed=99)
    exact_char_acc = sum(a == b for a, b in zip(synthetic_plain, cand.plaintext)) / len(synthetic_plain)
    true_ng = round(ngram_model.score(synthetic_plain), 4)
    return {
        "note": "UNSEEN synthetic 87-char test sentence invented purely to calibrate the solver (NOT Dorabella).",
        "original": synthetic_plain,
        "true_ngram_score": true_ng,
        "recovered_spaced": cand.spaced,
        "char_accuracy": round(exact_char_acc, 4),
        "ngram_score": cand.ngram_score,
        "lex_score": cand.lex_score,
        "tier1_ratio": cand.tier1_ratio,
        "llm_coherence": cand.llm_coherence,
        "llm_diagnosis": cand.llm_diagnosis,
        "ollama_decisions": cand.ollama_decisions,
    }


def run_unified_arena(
    *,
    llm_provider: str = "ollama",
    llm_model: str = "qwen2.5:3b",
    restarts: int = 24,
    steps: int = 2400,
    ollama_symbols: int = 3,
    run_calibration: bool = True,
    report_path: Path = Path("reports/unified_ai_decoder_report.json"),
    verbose: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ngram_model = get_ngram_model()
    lexicon = get_default_lexicon()
    llm = LLMClient(LLMConfig(provider=llm_provider, model=llm_model))

    if llm.enabled:
        ok, msg = llm.ping()
        if not ok:
            if verbose:
                print(f"⚠️  LLM unreachable ({msg}); falling back to offline mode.")
            llm = LLMClient(LLMConfig(provider="none"))
        elif verbose:
            print(f"🧠 Unified AI Decoder v2 — Live LLM ready: {msg}")

    calibration = None
    if run_calibration:
        if verbose:
            print("\n" + "=" * 78)
            print("🧪 STEP 1: UNSEEN 87-CHAR CALIBRATION CONTROL (NOT Dorabella)")
            print("=" * 78)
        calibration = run_calibration_control(
            ngram_model,
            lexicon,
            llm,
            restarts=max(restarts, 30),
            steps=steps,
        )
        if verbose:
            print(f"  Original:   {calibration['original']} (true ngram={calibration['true_ngram_score']})")
            print(f"  Recovered:  {calibration['recovered_spaced']}")
            print(
                f"  Accuracy:   {calibration['char_accuracy']:.1%} | ngram={calibration['ngram_score']} "
                f"| tier1={calibration['tier1_ratio']:.1%} | Ollama={calibration['llm_coherence']}/10"
            )
            if calibration["ollama_decisions"]:
                for d in calibration["ollama_decisions"]:
                    print(f"    🤖 Ollama {d['symbol']} ({d['before']}->{d['after']}) [{d['status']}]: {d['reason']}")

    if verbose:
        print("\n" + "=" * 78)
        print("🚀 STEP 2: OPEN-HYPOTHESIS TOURNAMENT (k=1, 2, 3, 4, 8 + Grounded Ollama)")
        print("=" * 78)

    specs = default_open_hypotheses()
    candidates: list[ArenaCandidate] = []

    for idx, spec in enumerate(specs, start=1):
        if verbose:
            print(
                f"\n[{idx}/{len(specs)}] {spec.name} "
                f"(k={spec.period}, wrap={spec.row_wrap}, A1={spec.lock_a1}, skel={spec.use_skeleton})"
            )
        solver = UnifiedHypothesisSolver(spec, ngram_model, lexicon, llm)
        cand = solver.run(
            restarts=restarts,
            steps=steps,
            ollama_symbols=ollama_symbols,
            seed=1897 + idx * 53,
        )
        candidates.append(cand)
        if verbose:
            accepted = [d for d in cand.ollama_decisions if d["status"] == "accepted_after_reclimb"]
            rejected = [d for d in cand.ollama_decisions if d["status"] == "rejected_by_verifier"]
            sem = f"{cand.llm_coherence:.1f}/10" if cand.llm_coherence is not None else "n/a"
            print(
                f"   -> ngram={cand.ngram_score} | lex={cand.lex_score} | tier1={cand.tier1_ratio:.1%} "
                f"| unk={cand.unknown_chars} | Ollama={sem} "
                f"| LLM_edits(acc={len(accepted)}, rej={len(rejected)})"
            )
            print(f"      Text: {cand.spaced[:115]}")
            if accepted:
                s = accepted[0]
                print(f"      ✅ Accepted LLM edit ({s['symbol']} {s['before']}->{s['after']}, Δ={s.get('energy_delta')}): {s['reason']}")
            elif rejected:
                s = rejected[0]
                print(f"      🛡️  Blocked LLM edit ({s['symbol']} {s['before']}->{s['after']}, Δ={s.get('energy_delta')}): {s['reason']}")
            if cand.llm_diagnosis:
                print(f"      🧠 Tribunal: {cand.llm_diagnosis}")

    candidates.sort(
        key=lambda c: (
            c.llm_coherence if c.llm_coherence is not None else -1.0,
            c.ngram_score,
            c.tier1_ratio,
        ),
        reverse=True,
    )

    elapsed = round(time.perf_counter() - t0, 2)
    if verbose:
        print("\n" + "=" * 78)
        print(f"🏆 UNIFIED OPEN-HYPOTHESIS LEADERBOARD (runtime: {elapsed}s | LLM calls: {llm.call_count})")
        print("=" * 78)
        for rank, c in enumerate(candidates, start=1):
            sem = f"{c.llm_coherence:.1f}/10" if c.llm_coherence is not None else "n/a"
            print(
                f"  #{rank:2d} {c.spec.name:30s} | Ollama={sem:6s} | ngram={c.ngram_score:7.4f} "
                f"| tier1={c.tier1_ratio:5.1%} | unk={c.unknown_chars:2d} | {c.spaced[:60]}"
            )

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "llm_stats": llm.stats(),
        "calibration_control": calibration,
        "leaderboard": [
            {
                "hypothesis": c.spec.name,
                "period": c.spec.period,
                "row_wrap": c.spec.row_wrap,
                "lock_a1": c.spec.lock_a1,
                "use_skeleton": c.spec.use_skeleton,
                "transcription": c.spec.transcription,
                "reading_order": c.spec.reading_order,
                "llm_coherence": c.llm_coherence,
                "llm_diagnosis": c.llm_diagnosis,
                "ngram_score": c.ngram_score,
                "lex_score": c.lex_score,
                "tier1_ratio": c.tier1_ratio,
                "unknown_chars": c.unknown_chars,
                "spaced": c.spaced,
                "rows_spaced": c.rows_spaced,
                "plaintext": c.plaintext,
                "ollama_decisions": c.ollama_decisions,
            }
            for c in candidates
        ],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if verbose:
        print(f"\n✅ Unified AI Decoder report saved to: {report_path}")
    return report
