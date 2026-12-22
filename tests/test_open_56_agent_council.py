"""Unit tests for the 56-Agent Assumption-Free Open Cryptanalysis Council."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "solvers"))

from dorabella_agents.open_council import (
    OpenCouncilConfig,
    OpenCouncilOrchestrator,
    build_open_56_agent_roster,
)
from dorabella_agents.open_engines import (
    CTRL_PLAIN_87,
    columnar_dec,
    get_dorabella_streams,
    myszkowski_dec,
    myszkowski_enc,
    rotate_180_seq,
    sukhotin_vowels,
)


class TestOpen56AgentCouncil(unittest.TestCase):
    def test_roster_has_exact_56_unique_agents_across_8_divisions(self) -> None:
        roster = build_open_56_agent_roster()
        self.assertEqual(len(roster), 8)
        all_agents = [a for group in roster.values() for a in group]
        self.assertEqual(len(all_agents), 56)
        ids = {a.agent_id for a in all_agents}
        names = {a.name for a in all_agents}
        self.assertEqual(len(ids), 56)
        self.assertEqual(len(names), 56)

    def test_myszkowski_roundtrip_and_180_involution(self) -> None:
        seq = list(range(87))
        for kw in ("BELLA", "DORABELLA", "PENNY", "ELGAR"):
            enc = myszkowski_enc(seq, kw)
            dec = myszkowski_dec(enc, kw)
            self.assertEqual(dec, seq)

        streams = get_dorabella_streams()
        p = streams["proj_flat_idx"]
        self.assertEqual(len(p), 87)
        self.assertEqual(rotate_180_seq(rotate_180_seq(p, True), True), p)

    def test_sukhotin_identifies_vowels_on_english_control(self) -> None:
        from dorabella_agents.elastic_viterbi import LETTER_TO_IDX
        seq = [LETTER_TO_IDX[c] for c in CTRL_PLAIN_87]
        v = sukhotin_vowels(seq, max_vowels=5)
        self.assertTrue(len(v) >= 3)
        # E, A, I, O, U indices
        true_vowels = {LETTER_TO_IDX[c] for c in "AEIOU"}
        overlap = sum(1 for x in v if x in true_vowels)
        self.assertGreaterEqual(overlap, 2)


if __name__ == "__main__":
    unittest.main()
