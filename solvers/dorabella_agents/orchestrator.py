"""Multi-round Agentic Swarm Orchestrator for Dorabella Cryptanalysis.

Implements a closed-loop neuro-symbolic discovery architecture inspired by
multi-agent scientific/mathematical problem-solving pipelines:

  Round 1: Structural & Formal Verification Audit (Div 1 — 8 agents)
  Round 2: Parallel Row & 1897 Thematic Exploration (Div 2 + Div 3 — 24 agents)
  Round 3..N: Closed-Loop Joint Synthesis -> Evolutionary SA/Crossover/Tabu Repair
              -> 6-Critic Adversarial Tribunal -> Meta-Consensus & Conflict Diagnosis
              (Div 4 + Div 5 + Div 6 + Div 7 — 24 agents)
  Optional Stress-Test Suite: Comparative ablation across H0 (strict), H1 (row-wrap),
              H2 (45-deg orientation tolerance on highest-pressure repeated symbol),
              and H3 (anchor-free A1-only baseline).
"""

from __future__ import annotations

import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .agents import AgentContext, BaseAgent, build_56_agent_roster
from .blackboard import SwarmBlackboard, SwarmCandidate
from .cipher_kernel import CipherKernel, HypothesisMode
from .lexicon_engine import LexiconEngine, get_default_lexicon


@dataclass
class SwarmConfig:
    mode: HypothesisMode = HypothesisMode.STRICT_H0
    evolution_rounds: int = 2
    budget_scale: float = 1.0
    max_workers: int = 8
    seed: int = 1897
    run_stress_tests: bool = False
    stress_test_budget_scale: float = 0.65
    report_json: Path = Path("reports/agentic_swarm_report.json")
    dossier_md: Path = Path("reports/agentic_swarm_dossier.md")
    verbose: bool = True


@dataclass
class ModeRunResult:
    mode: HypothesisMode
    elapsed_seconds: float
    total_agents: int
    total_candidates: int
    round_history: list[dict[str, Any]]
    bottlenecks: list[dict[str, Any]]
    top_candidates: list[dict[str, Any]]
    agent_roster: list[dict[str, Any]]
    agent_stats: dict[str, dict[str, Any]]
    llm_reflections: list[dict[str, Any]]


class SwarmOrchestrator:
    """Coordinates all 56 agents across iterative research rounds."""

    def __init__(self, config: SwarmConfig) -> None:
        self.config = config
        self.lexicon: LexiconEngine = get_default_lexicon()

    def _log(self, msg: str) -> None:
        if self.config.verbose:
            print(msg, flush=True)

    def _run_agents_parallel(
        self,
        agents: Sequence[BaseAgent],
        kernel: CipherKernel,
        blackboard: SwarmBlackboard,
        round_num: int,
        base_seed: int,
        budget_scale: float,
    ) -> dict[str, dict[str, Any]]:
        results: dict[str, dict[str, Any]] = {}
        workers = max(1, min(self.config.max_workers, len(agents)))
        if workers == 1 or len(agents) <= 2:
            for idx, agent in enumerate(agents):
                ctx = AgentContext(
                    kernel=kernel,
                    lexicon=self.lexicon,
                    blackboard=blackboard,
                    round_num=round_num,
                    rng=random.Random(base_seed + round_num * 997 + idx * 37),
                    budget_scale=budget_scale,
                )
                results[agent.name] = agent.run(ctx)
            return results

        with ThreadPoolExecutor(max_workers=workers) as pool:
            future_map = {}
            for idx, agent in enumerate(agents):
                ctx = AgentContext(
                    kernel=kernel,
                    lexicon=self.lexicon,
                    blackboard=blackboard,
                    round_num=round_num,
                    rng=random.Random(base_seed + round_num * 997 + idx * 37),
                    budget_scale=budget_scale,
                )
                future_map[pool.submit(agent.run, ctx)] = agent.name
            for fut in as_completed(future_map):
                name = future_map[fut]
                results[name] = fut.result()
        return results

    def run_single_mode(
        self,
        mode: HypothesisMode,
        *,
        evolution_rounds: int | None = None,
        budget_scale: float | None = None,
    ) -> ModeRunResult:
        t0 = time.perf_counter()
        rounds = evolution_rounds if evolution_rounds is not None else self.config.evolution_rounds
        scale = budget_scale if budget_scale is not None else self.config.budget_scale

        kernel = CipherKernel(mode=mode)
        blackboard = SwarmBlackboard(mode=mode)
        roster = build_56_agent_roster()
        all_agents = [a for group in roster.values() for a in group]

        self._log(f"\n{'=' * 72}")
        self._log(f"🚀 DORABELLA 56-AGENT SWARM | Mode: {mode.value} | Rounds: {rounds} | Scale: {scale}")
        self._log(f"   Template R1: {kernel.model.template_rows()[0]}")
        self._log(f"   Template R2: {kernel.model.template_rows()[1]}")
        self._log(f"   Template R3: {kernel.model.template_rows()[2]}")
        self._log(f"{'=' * 72}")

        round_history: list[dict[str, Any]] = []

        # Phase 1: Division 1 — Cryptographic & Structural Analysts (8 agents)
        self._log("🔎 [Phase 1/4] Division 1 — Cryptographic & Structural Analysis (8 agents)...")
        self._run_agents_parallel(roster["Div1_Structural"], kernel, blackboard, 1, self.config.seed, scale)
        if blackboard.bottlenecks:
            for b in blackboard.bottlenecks:
                self._log(f"   ⚠️  BOTTLENECK [{b.severity}] {b.variable_id} (A{b.alphabet}:{b.symbol}): {b.summary}")

        # Phase 2: Division 2 + Division 3 — Row Explorers (12) + 1897 Thematic Generators (12)
        self._log("🧭 [Phase 2/4] Divisions 2 & 3 — Row Explorers (12) + 1897 Thematic Generators (12)...")
        self._run_agents_parallel(
            roster["Div2_RowExplorers"] + roster["Div3_Thematic"],
            kernel,
            blackboard,
            2,
            self.config.seed + 100,
            scale,
        )
        self._log(
            f"   Blackboard: R1={len(blackboard.row_tilings[1])} tilings, "
            f"R2={len(blackboard.row_tilings[2])}, R3={len(blackboard.row_tilings[3])}, "
            f"full candidates={len(blackboard.candidates)}"
        )

        # Phase 3: Closed-Loop Evolutionary Synthesis, Adversarial Critique & Repair (Div 4 + Div 5 + Div 6)
        for evo in range(1, rounds + 1):
            round_id = 2 + evo
            self._log(f"🧬 [Phase 3/4] Evolution Cycle {evo}/{rounds} — Joint CSP/SA/Genetic/Tabu (8) + Critics (6) + Meta (6)...")
            # First run Joint CSP & Bridge synthesizers + Meet-in-the-middle on round 1,
            # and heavy SA + Genetic + Tabu Repair on every round!
            if evo == 1:
                solvers_stage_a = roster["Div4_JointSolvers"][:5]
                solvers_stage_b = roster["Div4_JointSolvers"][5:]
                self._run_agents_parallel(solvers_stage_a, kernel, blackboard, round_id, self.config.seed + 200 * evo, scale)
                self._run_agents_parallel(solvers_stage_b, kernel, blackboard, round_id, self.config.seed + 300 * evo, scale)
            else:
                # Subsequent evolution rounds focus evolutionary breeding, SA, and exhaustive Tabu repair
                self._run_agents_parallel(roster["Div4_JointSolvers"][5:], kernel, blackboard, round_id, self.config.seed + 350 * evo, scale)
                self._run_agents_parallel([roster["Div4_JointSolvers"][0]], kernel, blackboard, round_id, self.config.seed + 390 * evo, scale * 0.7)

            # 6 Independent Critics evaluate top candidates
            self._run_agents_parallel(roster["Div5_Critics"], kernel, blackboard, round_id, self.config.seed + 400 * evo, scale)
            # Meta-Coordination & Consensus Voting
            self._run_agents_parallel(roster["Div6_Meta"], kernel, blackboard, round_id, self.config.seed + 500 * evo, scale)

            top = blackboard.top_candidates(limit=1, by_consensus=True)
            best = top[0] if top else None
            snap = {
                "cycle": evo,
                "total_candidates": len(blackboard.candidates),
                "best_id": best.candidate_id if best else None,
                "best_consensus_score": best.consensus_score if best else None,
                "best_base_score": round(best.base_score, 3) if best else None,
                "best_tier1_ratio": round(best.tier1_ratio, 3) if best else None,
                "best_unknown_chars": best.unknown_chars if best else None,
                "best_verdict": best.consensus_verdict if best else None,
                "best_spaced_rows": list(best.spaced_rows) if best else [],
            }
            round_history.append(snap)
            if best:
                self._log(
                    f"   Cycle {evo} Best [{best.candidate_id}] consensus={best.consensus_score:.3f} "
                    f"tier1={best.tier1_ratio:.1%} unk={best.unknown_chars} ({best.consensus_verdict})"
                )
                for idx, sr in enumerate(best.spaced_rows, start=1):
                    self._log(f"      R{idx}: {sr}")

        # Phase 4: Division 7 — LLM Reasoning Bridge (4 agents)
        self._log("🧠 [Phase 4/4] Division 7 — LLM Reasoning Bridge (4 agents)...")
        llm_res = self._run_agents_parallel(roster["Div7_LLMBridge"], kernel, blackboard, rounds + 3, self.config.seed + 900, scale)

        elapsed = round(time.perf_counter() - t0, 2)
        top_cands = [self._serialize_candidate(c) for c in blackboard.top_candidates(limit=12, by_consensus=True)]
        bottlenecks = [
            {
                "variable_id": b.variable_id,
                "alphabet": b.alphabet,
                "symbol": b.symbol,
                "positions": b.positions,
                "severity": b.severity,
                "summary": b.summary,
                "evidence": b.evidence,
            }
            for b in blackboard.bottlenecks
        ]
        roster_meta = [
            {"id": a.agent_id, "name": a.name, "division": a.division, "specialty": a.specialty}
            for a in all_agents
        ]
        llm_reflections = [{"agent": k, **v} for k, v in sorted(llm_res.items())]

        return ModeRunResult(
            mode=mode,
            elapsed_seconds=elapsed,
            total_agents=len(all_agents),
            total_candidates=len(blackboard.candidates),
            round_history=round_history,
            bottlenecks=bottlenecks,
            top_candidates=top_cands,
            agent_roster=roster_meta,
            agent_stats=dict(sorted(blackboard.agent_stats.items())),
            llm_reflections=llm_reflections,
        )

    def run(self) -> dict[str, Any]:
        primary = self.run_single_mode(self.config.mode)
        stress_results: dict[str, dict[str, Any]] = {}

        if self.config.run_stress_tests:
            stress_modes = [
                m for m in (
                    HypothesisMode.STRICT_H0,
                    HypothesisMode.ROW_WRAP_H1,
                    HypothesisMode.ORIENTATION_TOL_H2,
                    HypothesisMode.ANCHOR_FREE_H3,
                )
                if m != self.config.mode
            ]
            for m in stress_modes:
                res = self.run_single_mode(
                    m,
                    evolution_rounds=max(1, self.config.evolution_rounds - 1),
                    budget_scale=self.config.stress_test_budget_scale,
                )
                stress_results[m.value] = {
                    "elapsed_seconds": res.elapsed_seconds,
                    "total_candidates": res.total_candidates,
                    "bottlenecks": res.bottlenecks,
                    "top_candidates": res.top_candidates[:5],
                    "round_history": res.round_history,
                }

        report = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "architecture": "Dorabella 56-Agent Neuro-Symbolic Swarm (7 Divisions)",
            "primary_mode": primary.mode.value,
            "total_agents": primary.total_agents,
            "elapsed_seconds": primary.elapsed_seconds,
            "total_bijection_valid_candidates": primary.total_candidates,
            "round_history": primary.round_history,
            "bottlenecks": primary.bottlenecks,
            "top_candidates": primary.top_candidates,
            "llm_reflections": primary.llm_reflections,
            "stress_tests": stress_results,
            "agent_roster": primary.agent_roster,
            "agent_stats": primary.agent_stats,
        }

        self.config.report_json.parent.mkdir(parents=True, exist_ok=True)
        self.config.report_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        self.config.dossier_md.parent.mkdir(parents=True, exist_ok=True)
        self.config.dossier_md.write_text(self._render_markdown_dossier(report), encoding="utf-8")

        self._log(f"\n✅ Swarm report saved to: {self.config.report_json}")
        self._log(f"✅ Human dossier saved to: {self.config.dossier_md}")
        return report

    def _serialize_candidate(self, c: SwarmCandidate) -> dict[str, Any]:
        return {
            "id": c.candidate_id,
            "mode": c.mode.value,
            "consensus_score": c.consensus_score,
            "consensus_verdict": c.consensus_verdict,
            "base_score": round(c.base_score, 4),
            "tier1_ratio": round(c.tier1_ratio, 4),
            "unknown_chars": c.unknown_chars,
            "has_verbs_count": c.has_verbs_count,
            "bigram_hits": c.bigram_hits,
            "trigram_fluency": round(c.trigram_fluency, 4),
            "orientation_relaxations": c.orientation_relaxations,
            "author_agent": c.author_agent,
            "strategy": c.strategy,
            "rows": list(c.rows),
            "spaced_rows": list(c.spaced_rows),
            "bijection_maps": c.bijection_maps,
            "critiques": [
                {
                    "agent": cr.critic_agent,
                    "dimension": cr.dimension,
                    "score": cr.score,
                    "verdict": cr.verdict,
                    "notes": cr.notes,
                }
                for cr in c.critiques
            ],
        }

    def _render_markdown_dossier(self, report: dict[str, Any]) -> str:
        lines = [
            "# Dorabella 56-Agent Cryptanalysis Swarm — Dossier",
            "",
            f"- **Generated:** `{report['created_at']}`",
            f"- **Primary Hypothesis Mode:** `{report['primary_mode']}`",
            f"- **Active Agents:** `{report['total_agents']}` across 7 specialized divisions",
            f"- **Verified Bijection-Valid Candidates Explored:** `{report['total_bijection_valid_candidates']}`",
            f"- **Runtime:** `{report['elapsed_seconds']}s`",
            "",
            "## 1. Structural Bottlenecks Detected (Formal Kernel Audit)",
            "",
        ]
        if report["bottlenecks"]:
            for b in report["bottlenecks"]:
                lines.append(f"### [{b['severity']}] Coupled Variable `{b['variable_id']}` (A{b['alphabet']}:{b['symbol']})")
                lines.append(f"- **Positions:** {', '.join(b['positions'])}")
                lines.append(f"- **Finding:** {b['summary']}")
                lines.append("")
        else:
            lines.append("No critical single-variable lexical impossibility detected under this mode.\n")

        lines.append("## 2. Top Strictly Bijection-Valid Candidates (Primary Mode)\n")
        for idx, c in enumerate(report["top_candidates"][:5], start=1):
            lines.append(
                f"### #{idx} — `{c['id']}` | Consensus: `{c['consensus_score']}` | Verdict: `{c['consensus_verdict']}` | "
                f"Tier-1 English: `{c['tier1_ratio']:.1%}` | Unparsed chars: `{c['unknown_chars']}`"
            )
            lines.append(f"- **Author / Strategy:** `{c['author_agent']}` (`{c['strategy']}`)")
            for r_idx, sr in enumerate(c["spaced_rows"], start=1):
                lines.append(f"- **Row {r_idx}:** `{sr}`")
            lines.append("- **Raw rows:** " + " / ".join(f"`{r}`" for r in c["rows"]))
            lines.append("- **6-Critic Tribunal:**")
            for cr in c["critiques"]:
                lines.append(f"  - `{cr['agent']}` ({cr['dimension']}): **{cr['verdict']}** ({cr['score']}) — {cr['notes']}")
            lines.append("")

        if report["stress_tests"]:
            lines.append("## 3. Comparative Hypothesis Stress-Tests (Ablation Study)\n")
            lines.append("| Hypothesis Mode | Best Consensus | Tier-1 English | Unparsed Chars | Best Spaced Preview |")
            lines.append("| --- | ---: | ---: | ---: | --- |")
            p_best = report["top_candidates"][0] if report["top_candidates"] else None
            if p_best:
                prev = " / ".join(p_best["spaced_rows"])
                lines.append(
                    f"| `{report['primary_mode']}` (primary) | {p_best['consensus_score']} | {p_best['tier1_ratio']:.1%} | {p_best['unknown_chars']} | `{prev}` |"
                )
            for mode_name, st in report["stress_tests"].items():
                best = st["top_candidates"][0] if st["top_candidates"] else None
                if best:
                    prev = " / ".join(best["spaced_rows"])
                    lines.append(
                        f"| `{mode_name}` | {best['consensus_score']} | {best['tier1_ratio']:.1%} | {best['unknown_chars']} | `{prev}` |"
                    )
            lines.append("")

        lines.append("## 4. 56-Agent Organization Roster\n")
        by_div: dict[str, list[dict[str, Any]]] = {}
        for a in report["agent_roster"]:
            by_div.setdefault(a["division"], []).append(a)
        for div, agents in by_div.items():
            lines.append(f"### {div} ({len(agents)} agents)")
            for a in agents:
                lines.append(f"- **{a['id']}** `{a['name']}` — {a['specialty']}")
            lines.append("")
        return "\n".join(lines)
