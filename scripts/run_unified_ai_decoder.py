#!/usr/bin/env python3
"""Run the Unified Open-Hypothesis AI Decoder v2 (Backoff N-grams + Hill-Climb + Grounded Ollama)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "solvers"))

from dorabella_agents.unified_arena import run_unified_arena


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified Multi-Hypothesis Dorabella AI Decoder v2 (k=1,2,3,4,8 + Grounded Ollama)."
    )
    parser.add_argument("--llm-provider", choices=["ollama", "gemini", "none"], default="ollama")
    parser.add_argument("--llm-model", default="qwen2.5:3b")
    parser.add_argument("--restarts", type=int, default=24, help="Shotgun SA + Hill-Climb restarts per hypothesis.")
    parser.add_argument("--steps", type=int, default=2400, help="Calibrated SA steps per restart.")
    parser.add_argument("--ollama-symbols", type=int, default=3, help="High-impact symbols reviewed by Ollama 'B vs C' agent.")
    parser.add_argument("--no-calibration", action="store_true", help="Skip the unseen 87-char synthetic calibration test.")
    parser.add_argument("--report", default="reports/unified_ai_decoder_report.json")
    args = parser.parse_args()

    run_unified_arena(
        llm_provider=args.llm_provider,
        llm_model=args.llm_model,
        restarts=args.restarts,
        steps=args.steps,
        ollama_symbols=args.ollama_symbols,
        run_calibration=not args.no_calibration,
        report_path=Path(args.report),
        verbose=True,
    )


if __name__ == "__main__":
    main()
