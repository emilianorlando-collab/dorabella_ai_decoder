"""Verification tests for the 56-Agent Dorabella Neuro-Symbolic Swarm.

These tests work identically against both the neutral public skeleton and any
local private hypothesis configuration in `dorabella_private_data.py`.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "solvers"))

from dorabella_agents.agents import build_56_agent_roster
from dorabella_agents.cipher_kernel import CipherKernel, HypothesisMode
from dorabella_agents.lexicon_engine import get_default_lexicon
from dorabella_agents.orchestrator import SwarmConfig, SwarmOrchestrator


class TestDorabellaAgenticSwarm(unittest.TestCase):
    def test_roster_has_56_distinct_agents_across_7_divisions(self) -> None:
        roster = build_56_agent_roster()
        self.assertEqual(len(roster), 7)
        all_agents = [a for group in roster.values() for a in group]
        self.assertEqual(len(all_agents), 56)
        ids = [a.agent_id for a in all_agents]
        names = [a.name for a in all_agents]
        self.assertEqual(len(set(ids)), 56)
        self.assertEqual(len(set(names)), 56)

    def test_kernel_enforces_exact_lengths_a1_and_coupled_vars(self) -> None:
        kernel = CipherKernel(HypothesisMode.STRICT_H0)
        tpl = kernel.model.template_rows()
        self.assertEqual(len(tpl[0]), 29)
        self.assertEqual(len(tpl[1]), 31)
        self.assertEqual(len(tpl[2]), 27)
        # Alphabet 1 has 24 bound symbols
        self.assertEqual(len(kernel.model.base_state.maps[0]), 24)
        # Coupled variables exist across A2/A3/A4
        multi = [cv for cv in kernel.model.coupled_vars if len(cv.positions) >= 2]
        self.assertGreater(len(multi), 5)

    def test_lexicon_prefers_real_english_over_gibberish(self) -> None:
        lex = get_default_lexicon()
        good = lex.segment_text("DOYOUGOTOLONDONTOMORROW")
        bad = lex.segment_text("FWEHYRGLNLIRWESQFIARBWR")
        self.assertGreater(good.score, bad.score + 5.0)
        self.assertEqual(good.unknown_chars, 0)
        self.assertGreater(good.tier1_char_ratio, 0.95)
        self.assertIn("LONDON", good.displays)
        self.assertIn("TOMORROW", good.displays)

    def test_smoke_swarm_produces_strictly_valid_bijection_candidates(self) -> None:
        cfg = SwarmConfig(
            mode=HypothesisMode.STRICT_H0,
            evolution_rounds=1,
            budget_scale=0.30,
            max_workers=4,
            seed=42,
            run_stress_tests=False,
            report_json=ROOT / "reports" / "test_smoke_agentic_report.json",
            dossier_md=ROOT / "reports" / "test_smoke_agentic_dossier.md",
            verbose=False,
        )
        report = SwarmOrchestrator(cfg).run()
        self.assertEqual(report["total_agents"], 56)
        self.assertGreater(report["total_bijection_valid_candidates"], 0)
        kernel = CipherKernel(HypothesisMode.STRICT_H0)
        for cand in report["top_candidates"][:5]:
            val = kernel.validate_full_plaintext(cand["rows"])
            self.assertTrue(val.valid, f"Candidate {cand['id']} failed bijection audit: {val.errors}")


if __name__ == "__main__":
    unittest.main()
