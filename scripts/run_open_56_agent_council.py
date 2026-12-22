#!/usr/bin/env python3
"""Run the 56-Agent Assumption-Free Collaborative Cryptanalysis Council for Dorabella.

Usage:
  python3 scripts/run_open_56_agent_council.py --cycles 2 --llm-provider ollama --llm-model qwen2.5:3b
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "solvers"))

from dorabella_agents.open_council import OpenCouncilConfig, OpenCouncilOrchestrator


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the 56-Agent Assumption-Free Dorabella Cryptanalysis Council.")
    parser.add_argument("--cycles", type=int, default=2, help="Number of collaborative council cycles.")
    parser.add_argument("--budget-scale", type=float, default=1.0, help="Search depth multiplier (default 1.0).")
    parser.add_argument("--workers", type=int, default=6, help="Parallel worker threads per division.")
    parser.add_argument("--seed", type=int, default=1897, help="Base random seed.")
    parser.add_argument("--llm-provider", choices=["ollama", "none"], default="ollama")
    parser.add_argument("--llm-model", default="qwen2.5:3b")
    parser.add_argument("--report", default="reports/open_56_agent_council_report.json")
    parser.add_argument("--dossier", default="reports/open_56_agent_council_dossier.md")
    args = parser.parse_args()

    cfg = OpenCouncilConfig(
        cycles=args.cycles,
        budget_scale=args.budget_scale,
        max_workers=args.workers,
        seed=args.seed,
        llm_provider=args.llm_provider,
        llm_model=args.llm_model,
        report_json=Path(args.report),
        dossier_md=Path(args.dossier),
    )
    orch = OpenCouncilOrchestrator(cfg)
    orch.run()


if __name__ == "__main__":
    main()
