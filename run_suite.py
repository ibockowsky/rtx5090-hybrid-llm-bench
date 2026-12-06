#!/usr/bin/env python3
"""Unified runner for hybrid GPU+RAM llama.cpp benchmarks and report generation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from benchmarks import agentic, coding, context, speed, vision
from benchmarks.common import DEFAULT_BASE_URL, DEFAULT_SEED, BenchmarkError
import render_report

ALL_SUITES = ("speed", "coding", "thinking", "context", "agentic", "vision")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run selected hybrid GPU+RAM benchmark suites against a llama.cpp router."
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="llama.cpp router base URL")
    parser.add_argument("--models", nargs="+", required=True, help="Model IDs exposed by the router")
    parser.add_argument(
        "--suites",
        nargs="+",
        choices=list(ALL_SUITES),
        default=["speed", "coding", "context", "agentic"],
        help="Suites to execute in order",
    )
    parser.add_argument("--results-dir", default="results", help="Directory for JSON outputs")
    parser.add_argument("--charts-dir", default="charts", help="Directory for generated SVG charts")
    parser.add_argument("--report-out", default="REPORT.md", help="Generated Markdown leaderboard path")
    parser.add_argument("--targets-k", nargs="+", type=int, default=[8, 32, 64, 110], help="Context targets (Ki-tok)")
    parser.add_argument("--max-tokens", type=int, default=20480, help="Max output tokens for coding suite")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed")
    parser.add_argument("--vram-cmd", default=None, help="Shell command returning 'used_mib,total_mib'")
    parser.add_argument("--hardware", default=None, help="Human-readable hardware summary for charts")
    parser.add_argument("--no-render", action="store_true", help="Skip automatic chart & REPORT.md generation")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    try:
        for suite in args.suites:
            if suite == "speed":
                speed.run_suite(
                    args.base_url,
                    args.models,
                    results_dir / "speed.json",
                    seed=args.seed,
                    vram_cmd=args.vram_cmd,
                    hardware=args.hardware,
                )
            elif suite == "coding":
                coding.run_suite(
                    args.base_url,
                    args.models,
                    results_dir / "coding.json",
                    thinking="default",
                    seed=args.seed,
                    max_tokens=args.max_tokens,
                    hardware=args.hardware,
                )
            elif suite == "thinking":
                coding.run_suite(
                    args.base_url,
                    args.models,
                    results_dir / "thinking.json",
                    thinking="both",
                    seed=args.seed,
                    max_tokens=args.max_tokens,
                    hardware=args.hardware,
                )
            elif suite == "context":
                context.run_suite(
                    args.base_url,
                    args.models,
                    results_dir / "context.json",
                    targets_k=args.targets_k,
                    seed=args.seed,
                    hardware=args.hardware,
                )
            elif suite == "agentic":
                agentic.run_suite(
                    args.base_url,
                    args.models,
                    results_dir / "agentic.json",
                    seed=args.seed,
                    hardware=args.hardware,
                )
            elif suite == "vision":
                vision.run_suite(
                    args.base_url,
                    args.models,
                    results_dir / "vision.json",
                    seed=args.seed,
                    hardware=args.hardware,
                )
    except BenchmarkError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1

    if not args.no_render:
        render_report.generate_all(results_dir, Path(args.charts_dir), Path(args.report_out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
