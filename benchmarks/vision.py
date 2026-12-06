"""Developer multimodal / vision benchmark across 4 deterministic 920x520 PNGs (16 checks)."""

from __future__ import annotations

import argparse
import base64
import sys
import time
from pathlib import Path
from typing import Any

from benchmarks.common import (
    DEFAULT_BASE_URL,
    DEFAULT_SEED,
    REPO_ROOT,
    BenchmarkError,
    detect_hardware_label,
    extract_json_object,
    http_json,
    load_model,
    mtp_acceptance_pct,
    normalize_url,
    unload_all,
    write_json,
)

DEFAULT_MAX_TOKENS = 4096
REQUEST_TIMEOUT_SECONDS = 240
FIXTURES_DIR = REPO_ROOT / "fixtures" / "vision"


def image_to_data_url(image_path: Path) -> str:
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def score_terminal(parsed: dict[str, Any] | None) -> dict[str, bool]:
    if not parsed:
        return {"file_and_line": False, "function_name": False, "ledger_id": False, "test_counts": False}
    return {
        "file_and_line": "src/payments/settlement.py" in str(parsed.get("source_file", "")).strip() and parsed.get("line_number") == 248,
        "function_name": str(parsed.get("function_name", "")).strip() == "reconcile_batch",
        "ledger_id": str(parsed.get("ledger_id", "")).strip() == "TX-90418-EUR",
        "test_counts": parsed.get("failed_count") == 3 and parsed.get("passed_count") == 19,
    }


def score_dashboard(parsed: dict[str, Any] | None) -> dict[str, bool]:
    if not parsed:
        return {"error_budget_pct": False, "spike_day": False, "spike_value_ms": False, "delta_thu_minus_mon": False}
    budget = parsed.get("error_budget_remaining_pct")
    return {
        "error_budget_pct": isinstance(budget, (int, float)) and abs(float(budget) - 62.4) < 0.05,
        "spike_day": str(parsed.get("spike_day", "")).strip().lower() in ("thu", "thursday"),
        "spike_value_ms": parsed.get("spike_value_ms") == 486,
        "delta_thu_minus_mon": parsed.get("delta_thu_minus_mon_ms") == 374,
    }


def score_ui_defects(parsed: dict[str, Any] | None) -> dict[str, bool]:
    if not parsed:
        return {"overlapping_badge": False, "clipped_button": False, "misaligned_button": False, "enterprise_price": False}
    price = parsed.get("enterprise_price_usd")
    return {
        "overlapping_badge": "SAVE 20%" in str(parsed.get("overlapping_badge_text", "")).strip().upper(),
        "clipped_button": parsed.get("clipped_button_present") is True,
        "misaligned_button": str(parsed.get("misaligned_button_label", "")).strip().lower() == "cancel",
        "enterprise_price": price == 149 or str(price).strip().lstrip("$") == "149",
    }


def score_architecture(parsed: dict[str, Any] | None) -> dict[str, bool]:
    if not parsed:
        return {"edge_to_order_port": False, "order_retries": False, "timeout_target": False, "client_to_replica_hops": False}
    target = str(parsed.get("payment_timeout_target", "")).upper()
    return {
        "edge_to_order_port": parsed.get("edge_to_order_port") == 8443,
        "order_retries": parsed.get("order_to_payment_retries") == 3,
        "timeout_target": "DLQ-07" in target or "DEAD-LETTER" in target,
        "client_to_replica_hops": parsed.get("client_to_replica_hops") == 5,
    }


VISION_TASKS: list[tuple[str, str, str, Any]] = [
    (
        "terminal_ocr",
        "01_terminal_stacktrace.png",
        (
            "Inspect this terminal screenshot carefully and return ONLY a single JSON object matching:\n"
            '{"source_file": "<deepest failing production source file path>", "line_number": <int>, '
            '"function_name": "<exact function name>", "ledger_id": "<exact ledger_id>", '
            '"failed_count": <int>, "passed_count": <int>}'
        ),
        score_terminal,
    ),
    (
        "dashboard_chart",
        "02_metrics_dashboard.png",
        (
            "Inspect this observability dashboard screenshot and return ONLY a single JSON object matching:\n"
            '{"error_budget_remaining_pct": <number>, "spike_day": "<Mon/Tue/Wed/Thu/Fri/Sat>", '
            '"spike_value_ms": <int>, "delta_thu_minus_mon_ms": <int>}'
        ),
        score_dashboard,
    ),
    (
        "ui_defects",
        "03_ui_layout_defects.png",
        (
            "Inspect this UI modal screenshot for visual layout defects and return ONLY a single JSON object matching:\n"
            '{"overlapping_badge_text": "<exact text on pill overlapping heading>", "clipped_button_present": <bool>, '
            '"misaligned_button_label": "<exact label of dropped footer button>", "enterprise_price_usd": <int>}'
        ),
        score_ui_defects,
    ),
    (
        "arch_topology",
        "04_architecture_diagram.png",
        (
            "Trace the directed arrows in this microservice topology diagram and return ONLY a single JSON object matching:\n"
            '{"edge_to_order_port": <int>, "order_to_payment_retries": <int>, '
            '"payment_timeout_target": "<destination name and code on timeout>", "client_to_replica_hops": <int>}'
        ),
        score_architecture,
    ),
]


def benchmark_model(
    base_url: str,
    model_id: str,
    *,
    seed: int = DEFAULT_SEED,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> dict[str, Any]:
    print(f"\n=== [vision] {model_id} ===", flush=True)
    unload_all(base_url)
    load_s = load_model(base_url, model_id)
    print(f"Loaded in {load_s:.1f}s", flush=True)

    tasks_out: dict[str, Any] = {}
    for task_name, filename, prompt, scorer in VISION_TASKS:
        img_path = FIXTURES_DIR / filename
        if not img_path.is_file():
            raise BenchmarkError(f"Missing vision fixture: {img_path}")
        t0 = time.monotonic()
        resp = http_json(
            base_url,
            "/v1/chat/completions",
            method="POST",
            body={
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": image_to_data_url(img_path)}},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
                "max_tokens": max_tokens,
                "seed": seed,
                "cache_prompt": False,
            },
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        wall_s = time.monotonic() - t0
        content = resp["choices"][0]["message"].get("content") or ""
        timings = resp.get("timings", {})
        parsed = extract_json_object(content)
        checks = scorer(parsed)
        passed = sum(int(v) for v in checks.values())
        prompt_ms = float(timings.get("prompt_ms") or 0.0)
        decode_n = int(timings.get("predicted_n") or 0)
        decode_tps = round(float(timings.get("predicted_per_second") or 0.0), 1)
        tasks_out[task_name] = {
            "fixture": filename,
            "passed": passed,
            "total": len(checks),
            "checks": checks,
            "json_valid": parsed is not None,
            "prompt_tokens": int(timings.get("prompt_n") or 0),
            "prefill_s": round(prompt_ms / 1000.0, 2),
            "prefill_tps": round(float(timings.get("prompt_per_second") or 0.0), 1),
            "decode_tokens": decode_n,
            "decode_tps": decode_tps,
            "mtp_acceptance_pct": mtp_acceptance_pct(timings),
            "wall_s": round(wall_s, 1),
        }
        print(
            f"  [{task_name:15s}] {passed}/{len(checks)} | img {prompt_ms/1000.0:4.2f}s | "
            f"{decode_n:4d} tok @ {decode_tps:5.1f} t/s | wall {wall_s:4.1f}s",
            flush=True,
        )

    return {
        "model": model_id,
        "load_seconds": load_s,
        "total_passed": sum(t["passed"] for t in tasks_out.values()),
        "total_checks": sum(t["total"] for t in tasks_out.values()),
        "total_decode_tokens": sum(t["decode_tokens"] for t in tasks_out.values()),
        "total_wall_s": round(sum(t["wall_s"] for t in tasks_out.values()), 1),
        "avg_prefill_s": round(sum(t["prefill_s"] for t in tasks_out.values()) / max(1, len(tasks_out)), 2),
        "avg_decode_tps": round(sum(t["decode_tps"] for t in tasks_out.values()) / max(1, len(tasks_out)), 1),
        "tasks": tasks_out,
    }


def run_suite(
    base_url: str,
    models: list[str],
    out_path: Path,
    *,
    seed: int = DEFAULT_SEED,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    hardware: str | None = None,
) -> dict[str, Any]:
    url = normalize_url(base_url)
    results = [benchmark_model(url, m, seed=seed, max_tokens=max_tokens) for m in models]
    payload = {
        "hardware": detect_hardware_label(url, hardware),
        "image_resolution": "920x520",
        "results": results,
    }
    write_json(out_path, payload)
    print(f"Saved vision results to {out_path}", flush=True)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Developer multimodal vision benchmark.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--hardware", default=None)
    parser.add_argument("--out", default="results/vision.json")
    args = parser.parse_args(argv)
    try:
        run_suite(args.base_url, args.models, Path(args.out), seed=args.seed, max_tokens=args.max_tokens, hardware=args.hardware)
    except BenchmarkError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
