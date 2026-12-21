#!/usr/bin/env python3
"""Run the 56-Agent Neuro-Symbolic Dorabella Cryptanalysis Swarm."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "solvers"))

from dorabella_agents.cipher_kernel import HypothesisMode
from dorabella_agents.orchestrator import SwarmConfig, SwarmOrchestrator


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the 56-Agent Dorabella Agentic AI Cryptanalysis Swarm."
    )
    parser.add_argument(
        "--mode",
        choices=[m.value for m in HypothesisMode],
        default=HypothesisMode.STRICT_H0.value,
        help="Primary cryptographic hypothesis mode (default: strict_h0).",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=2,
        help="Number of evolutionary synthesis/critique/repair cycles (default: 2).",
    )
    parser.add_argument(
        "--budget-scale",
        type=float,
        default=1.0,
        help="Search depth multiplier (e.g. 0.5 fast smoke, 1.0 standard, 2.0 deep).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Parallel worker threads for agent divisions (default: 8).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1897,
        help="Random seed for reproducibility (default: 1897).",
    )
    parser.add_argument(
        "--llm-provider",
        choices=["none", "ollama", "gemini"],
        default="none",
        help="Semantic LLM provider for Division 7 agents (default: none; use 'ollama' for local Mac LLM).",
    )
    parser.add_argument(
        "--llm-model",
        default="qwen2.5:3b",
        help="Model name for Ollama or Gemini (default: qwen2.5:3b).",
    )
    parser.add_argument(
        "--ollama-url",
        default="http://127.0.0.1:11434",
        help="Base URL for local Ollama server (default: http://127.0.0.1:11434).",
    )
    parser.add_argument(
        "--stress-tests",
        action="store_true",
        help="Also run comparative ablation across all 4 hypothesis modes (H0, H1, H2, H3).",
    )
    parser.add_argument(
        "--report",
        default="reports/agentic_swarm_report.json",
        help="Output path for full JSON swarm report.",
    )
    parser.add_argument(
        "--dossier",
        default="reports/agentic_swarm_dossier.md",
        help="Output path for human-readable Markdown dossier.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress live progress output.",
    )
    args = parser.parse_args()

    cfg = SwarmConfig(
        mode=HypothesisMode(args.mode),
        evolution_rounds=args.rounds,
        budget_scale=args.budget_scale,
        max_workers=args.workers,
        seed=args.seed,
        run_stress_tests=args.stress_tests,
        llm_provider=args.llm_provider,
        llm_model=args.llm_model,
        ollama_url=args.ollama_url,
        report_json=Path(args.report),
        dossier_md=Path(args.dossier),
        verbose=not args.quiet,
    )
    orchestrator = SwarmOrchestrator(cfg)
    orchestrator.run()


if __name__ == "__main__":
    main()
