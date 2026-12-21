"""Shared Multi-Agent Blackboard for the 56-Agent Dorabella Swarm.

Every agent reads from and publishes to this structured Blackboard:
- Verified complete or partial plaintext candidates (strictly validated by CipherKernel)
- Per-row valid lexical tilings discovered by Row Explorer and Thematic agents
- Coupled-variable hypotheses (e.g. v1, v5, v6, v10...)
- Critic evaluations, adversarial challenges, and consensus votes
- Inter-agent messages and bottleneck conflict diagnoses
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

from .cipher_kernel import HypothesisMode


@dataclass
class RowTiling:
    row: int  # 1, 2, or 3
    text: str
    words: tuple[str, ...]
    displays: tuple[str, ...]
    score: float
    tier1_ratio: float
    unknown_chars: int
    author_agent: str
    theme: str = "general"


@dataclass
class AgentCritique:
    critic_agent: str
    dimension: str  # vocabulary | syntax | boundaries | ngram | historical | adversarial
    score: float  # -10..+10
    verdict: str  # approve | revise | reject
    notes: str


@dataclass
class SwarmCandidate:
    candidate_id: str
    mode: HypothesisMode
    rows: tuple[str, str, str]
    spaced_rows: tuple[str, ...]
    bijection_maps: list[dict[str, str]]
    chosen_symbols: tuple[str, ...]
    base_score: float
    tier1_ratio: float
    unknown_chars: int
    has_verbs_count: int
    bigram_hits: int
    trigram_fluency: float
    author_agent: str
    strategy: str
    orientation_relaxations: int = 0
    critiques: list[AgentCritique] = field(default_factory=list)
    consensus_score: float = -999.0
    consensus_verdict: str = "pending"
    llm_semantic_score: float | None = None
    llm_semantic_notes: str = ""

    @property
    def flat_key(self) -> str:
        return f"{self.mode.value}|{'|'.join(self.rows)}"


@dataclass
class AgentMessage:
    round_num: int
    sender: str
    division: str
    topic: str
    payload: dict[str, Any]


@dataclass
class BottleneckDiagnosis:
    variable_id: str
    alphabet: int
    symbol: str
    positions: list[str]
    severity: str
    summary: str
    evidence: dict[str, Any]


class SwarmBlackboard:
    """Thread-safe shared memory and message bus for all 56 agents."""

    def __init__(self, mode: HypothesisMode) -> None:
        self.mode = mode
        self._lock = threading.RLock()
        self.messages: list[AgentMessage] = []
        self.row_tilings: dict[int, dict[str, RowTiling]] = {1: {}, 2: {}, 3: {}}
        self.candidates: dict[str, SwarmCandidate] = {}
        self.bottlenecks: list[BottleneckDiagnosis] = []
        self.coupled_priors: dict[str, dict[str, float]] = {}
        self.agent_stats: dict[str, dict[str, Any]] = {}
        self.rejected_patterns: set[str] = set()
        self.stress_test_summaries: dict[str, dict[str, Any]] = {}
        self.semantic_phrase_seeds: dict[int, list[tuple[int, str, str]]] = {1: [], 2: [], 3: []}
        self._counter = 0

    def post_message(
        self,
        round_num: int,
        sender: str,
        division: str,
        topic: str,
        payload: dict[str, Any],
    ) -> None:
        with self._lock:
            self.messages.append(AgentMessage(round_num, sender, division, topic, payload))

    def record_agent_stat(self, agent_name: str, stats: dict[str, Any]) -> None:
        with self._lock:
            self.agent_stats[agent_name] = stats

    def add_row_tiling(self, tiling: RowTiling, max_per_row: int = 400) -> None:
        with self._lock:
            bucket = self.row_tilings[tiling.row]
            existing = bucket.get(tiling.text)
            if existing is None or tiling.score > existing.score:
                bucket[tiling.text] = tiling
            if len(bucket) > max_per_row * 2:
                ranked = sorted(bucket.values(), key=lambda t: t.score, reverse=True)[:max_per_row]
                self.row_tilings[tiling.row] = {t.text: t for t in ranked}

    def top_row_tilings(self, row: int, limit: int = 40) -> list[RowTiling]:
        with self._lock:
            items = list(self.row_tilings[row].values())
        items.sort(key=lambda t: t.score, reverse=True)
        return items[:limit]

    def add_candidate(self, cand: SwarmCandidate, max_candidates: int = 300) -> SwarmCandidate:
        with self._lock:
            existing = self.candidates.get(cand.flat_key)
            if existing is not None:
                if cand.base_score > existing.base_score:
                    existing.base_score = cand.base_score
                    existing.spaced_rows = cand.spaced_rows
                return existing
            self._counter += 1
            cand.candidate_id = f"C{self._counter:04d}"
            self.candidates[cand.flat_key] = cand
            if len(self.candidates) > max_candidates * 2:
                ranked = sorted(
                    self.candidates.values(),
                    key=lambda c: (c.consensus_score if c.consensus_score > -900.0 else c.base_score),
                    reverse=True,
                )[:max_candidates]
                self.candidates = {c.flat_key: c for c in ranked}
            return cand

    def top_candidates(self, limit: int = 20, by_consensus: bool = False) -> list[SwarmCandidate]:
        with self._lock:
            items = list(self.candidates.values())
        if by_consensus:
            items.sort(
                key=lambda c: (c.consensus_score, c.tier1_ratio, -c.unknown_chars, c.base_score),
                reverse=True,
            )
        else:
            items.sort(
                key=lambda c: (c.base_score, c.tier1_ratio, -c.unknown_chars),
                reverse=True,
            )
        return items[:limit]

    def add_bottleneck(self, diag: BottleneckDiagnosis) -> None:
        with self._lock:
            self.bottlenecks.append(diag)

    def bump_coupled_prior(self, var_id: str, letter: str, delta: float) -> None:
        with self._lock:
            slot = self.coupled_priors.setdefault(var_id, {})
            slot[letter] = slot.get(letter, 0.0) + delta

    def add_semantic_phrase_seed(self, row: int, col0: int, phrase_canon: str, display: str) -> None:
        with self._lock:
            bucket = self.semantic_phrase_seeds[row]
            entry = (col0, phrase_canon, display)
            if entry not in bucket:
                bucket.append(entry)

    def get_semantic_phrase_seeds(self, row: int) -> list[tuple[int, str, str]]:
        with self._lock:
            return list(self.semantic_phrase_seeds[row])
