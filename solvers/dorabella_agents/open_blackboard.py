"""Assumption-Free Shared Blackboard for the 56-Agent Open Cryptanalysis Council.

Unlike `blackboard.py` (which is coupled to the 4-alphabet `CipherKernel`), this
Blackboard makes ZERO prior assumptions about period, key, transcription, or
cipher mechanism. All 56 specialized agents across 8 Divisions publish and read:
  - Forensic intelligence (IoC curves, Row 3 anomaly, Kasiski repeats, Sukhotin vowels)
  - Synthetic calibration controls & matched Shuffled-Dorabella Null Floors
  - Falsified-family memory (so the swarm builds on prior math instead of repeating)
  - Open cipher candidates from ANY family (transposition, polyalphabetic, grid,
    two-regime, elastic, crossbred) with exact DOF & null-margin tracking
  - Multi-critic audit verdicts & live Ollama strategic guidance across cycles
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ControlBenchmark:
    family: str
    control_name: str
    synthetic_accuracy: float  # 0.0..1.0 (or -1.0 if exact algebraic/N/A)
    synthetic_ngram: float
    null_floor_ngram: float
    dof: int  # Effective free parameters (for BIC/overfitting audit)
    calibrated: bool  # True if solver reliably cracks its own synthetic control
    notes: str = ""


@dataclass
class OpenCritique:
    critic_id: str
    dimension: str  # null_margin | calibration | lexicon | syntax | historical | parsimony | ollama
    score: float  # 0.0..10.0
    verdict: str  # PROMISING | NOISE | INCONCLUSIVE | VETO_OVERFIT | VETO_WORD_SALAD
    notes: str


@dataclass
class OpenCandidate:
    candidate_id: str
    family: str
    hypothesis_name: str
    transcription: str  # "project" | "sams" | "both"
    author_agent: str
    cycle: int
    plaintext: str
    spaced: str
    ngram_score: float
    raw_ngram_score: float
    tier1_ratio: float
    unknown_chars: int
    dof: int
    null_floor: float | None = None
    margin_over_null: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    critiques: list[OpenCritique] = field(default_factory=list)
    council_score: float = -999.0
    council_verdict: str = "PENDING"
    ollama_score: float | None = None
    ollama_diagnosis: str = ""

    @property
    def dedup_key(self) -> str:
        return f"{self.family}|{self.hypothesis_name}|{self.plaintext[:32]}"


@dataclass
class ForensicFinding:
    agent_id: str
    topic: str
    significance: str  # HIGH | MEDIUM | INFO
    summary: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class InterAgentMessage:
    cycle: int
    sender: str
    division: str
    topic: str
    payload: dict[str, Any]


class OpenBlackboard:
    """Thread-safe shared memory & evidence bus for the 56-Agent Open Council."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.forensics: list[ForensicFinding] = []
        self.forensic_index: dict[str, Any] = {}
        self.controls: dict[str, ControlBenchmark] = {}
        self.falsified_families: dict[str, str] = {}
        self.candidates: dict[str, OpenCandidate] = {}
        self.messages: list[InterAgentMessage] = []
        self.agent_runs: dict[str, list[dict[str, Any]]] = {}
        self.cycle_strategies: list[dict[str, Any]] = []
        self.active_focus_families: list[str] = []
        self._cand_counter = 0

    def post_forensic(self, finding: ForensicFinding) -> None:
        with self._lock:
            self.forensics.append(finding)
            self.forensic_index[finding.topic] = finding.data

    def register_control(self, bench: ControlBenchmark) -> None:
        with self._lock:
            self.controls[bench.family] = bench

    def get_control(self, family: str) -> ControlBenchmark | None:
        with self._lock:
            return self.controls.get(family)

    def mark_falsified(self, family: str, reason: str) -> None:
        with self._lock:
            self.falsified_families[family] = reason

    def post_message(
        self,
        cycle: int,
        sender: str,
        division: str,
        topic: str,
        payload: dict[str, Any],
    ) -> None:
        with self._lock:
            self.messages.append(InterAgentMessage(cycle, sender, division, topic, payload))

    def record_agent_run(self, agent_id: str, cycle: int, stats: dict[str, Any]) -> None:
        with self._lock:
            self.agent_runs.setdefault(agent_id, []).append({"cycle": cycle, **stats})

    def add_candidate(self, cand: OpenCandidate, max_keep: int = 400) -> OpenCandidate:
        with self._lock:
            ctrl = self.controls.get(cand.family)
            if cand.null_floor is None and ctrl is not None:
                cand.null_floor = ctrl.null_floor_ngram
            if cand.null_floor is not None:
                cand.margin_over_null = round(cand.ngram_score - cand.null_floor, 4)

            key = cand.dedup_key
            existing = self.candidates.get(key)
            if existing is not None:
                if cand.ngram_score > existing.ngram_score:
                    existing.ngram_score = cand.ngram_score
                    existing.raw_ngram_score = cand.raw_ngram_score
                    existing.spaced = cand.spaced
                    existing.tier1_ratio = cand.tier1_ratio
                    existing.unknown_chars = cand.unknown_chars
                    existing.margin_over_null = cand.margin_over_null
                    existing.metadata.update(cand.metadata)
                return existing

            self._cand_counter += 1
            cand.candidate_id = f"OC{self._cand_counter:04d}"
            self.candidates[key] = cand
            if len(self.candidates) > max_keep * 2:
                ranked = sorted(
                    self.candidates.values(),
                    key=lambda c: (
                        c.council_score if c.council_score > -900 else (c.margin_over_null if c.margin_over_null is not None else c.ngram_score),
                        c.ngram_score,
                    ),
                    reverse=True,
                )[:max_keep]
                self.candidates = {c.dedup_key: c for c in ranked}
            return cand

    def all_candidates(self) -> list[OpenCandidate]:
        with self._lock:
            return list(self.candidates.values())

    def top_candidates(
        self,
        limit: int = 20,
        *,
        by_council: bool = False,
        family: str | None = None,
    ) -> list[OpenCandidate]:
        with self._lock:
            items = list(self.candidates.values())
        if family is not None:
            items = [c for c in items if c.family == family]
        if by_council:
            items.sort(
                key=lambda c: (
                    c.ollama_score if c.ollama_score is not None else -1.0,
                    c.council_score,
                    c.margin_over_null if c.margin_over_null is not None else -9.0,
                    c.ngram_score,
                ),
                reverse=True,
            )
        else:
            items.sort(
                key=lambda c: (
                    c.margin_over_null if c.margin_over_null is not None else (c.ngram_score + 3.0),
                    c.ngram_score,
                    c.tier1_ratio,
                ),
                reverse=True,
            )
        return items[:limit]
