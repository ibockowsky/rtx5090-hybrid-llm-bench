"""Agentic OpenAI Jinja tool-calling and multi-turn debugging benchmark (4 flows, 12 checks)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from benchmarks.common import (
    DEFAULT_BASE_URL,
    DEFAULT_SEED,
    BenchmarkError,
    detect_hardware_label,
    http_json,
    load_model,
    normalize_url,
    unload_all,
    write_json,
)

DEFAULT_MAX_TOKENS = 4096
REQUEST_TIMEOUT_SECONDS = 240


def chat_step(
    base_url: str,
    model_id: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    seed: int,
    max_tokens: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    resp = http_json(
        base_url,
        "/v1/chat/completions",
        method="POST",
        body={
            "model": model_id,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "max_tokens": max_tokens,
            "seed": seed,
            "cache_prompt": True,
        },
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    return resp["choices"][0]["message"], resp.get("timings", {})


def parse_tool_args(raw: Any) -> tuple[dict[str, Any] | None, str | None]:
    if isinstance(raw, dict):
        return raw, None
    if not isinstance(raw, str):
        return None, f"unexpected arguments type: {type(raw).__name__}"
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            return None, "arguments JSON is not an object"
        return parsed, None
    except json.JSONDecodeError as err:
        return None, f"invalid JSON arguments: {err}"


SCENARIO_1_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_service_metrics",
            "description": "Return error rate and latency metrics for a microservice.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string", "enum": ["auth-api", "billing-worker"]},
                    "window_minutes": {"type": "integer"},
                    "include_p99": {"type": "boolean"},
                },
                "required": ["service", "window_minutes", "include_p99"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_recent_deploys",
            "description": "Return the most recent deployments for a microservice.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string", "enum": ["auth-api", "billing-worker"]},
                    "limit": {"type": "integer"},
                },
                "required": ["service", "limit"],
                "additionalProperties": False,
            },
        },
    },
]

BUGGY_FILES: dict[str, str] = {
    "rates.py": (
        "from decimal import Decimal, ROUND_HALF_UP\n\n"
        "RATES = {'USD': Decimal('1.00'), 'EUR': Decimal('1.10'), 'GBP': Decimal('1.25')}\n\n"
        "def to_usd_cents(amount_str: str, currency: str) -> int:\n"
        "    if currency not in RATES:\n"
        "        raise ValueError(f'Unsupported currency: {currency}')\n"
        "    usd = Decimal(amount_str) * RATES[currency]\n"
        "    return int(usd * 100)\n"
    ),
    "ledger.py": (
        "from rates import to_usd_cents\n\n"
        "class Ledger:\n"
        "    def __init__(self) -> None:\n"
        "        self._entries: list[tuple[str, int]] = []\n"
        "        self._cached_total: int | None = None\n\n"
        "    def add(self, account: str, amount_str: str, currency: str) -> None:\n"
        "        cents = to_usd_cents(amount_str, currency)\n"
        "        self._entries.append((account, cents))\n\n"
        "    def total_usd_cents(self) -> int:\n"
        "        if self._cached_total is None:\n"
        "            self._cached_total = sum(c for _, c in self._entries)\n"
        "        return self._cached_total\n"
    ),
    "test_ledger.py": (
        "import unittest\n"
        "from ledger import Ledger\n"
        "from rates import to_usd_cents\n\n"
        "class TestLedger(unittest.TestCase):\n"
        "    def test_usd_exact(self):\n"
        "        self.assertEqual(to_usd_cents('10.25', 'USD'), 1025)\n\n"
        "    def test_eur_round_half_up(self):\n"
        "        self.assertEqual(to_usd_cents('1.005', 'EUR'), 111)\n\n"
        "    def test_gbp_half_cent_tie(self):\n"
        "        self.assertEqual(to_usd_cents('0.02', 'GBP'), 3)\n\n"
        "    def test_ledger_cache_invalidation(self):\n"
        "        led = Ledger()\n"
        "        led.add('alice', '10.00', 'USD')\n"
        "        self.assertEqual(led.total_usd_cents(), 1000)\n"
        "        led.add('bob', '5.00', 'EUR')\n"
        "        self.assertEqual(led.total_usd_cents(), 1550)\n\n"
        "    def test_negative_refund_invalidates_cache(self):\n"
        "        led = Ledger()\n"
        "        led.add('alice', '20.00', 'USD')\n"
        "        self.assertEqual(led.total_usd_cents(), 2000)\n"
        "        led.add('alice', '-4.00', 'GBP')\n"
        "        self.assertEqual(led.total_usd_cents(), 1500)\n\n"
        "    def test_unsupported_currency(self):\n"
        "        with self.assertRaises(ValueError):\n"
        "            to_usd_cents('1.00', 'JPY')\n\n"
        "if __name__ == '__main__':\n"
        "    unittest.main()\n"
    ),
}

SCENARIO_2_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List all files in the workspace.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact substring in a workspace file (cannot edit test files).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run the Python unit test suite and return exit code and output.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
]

SCENARIO_3_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "describe_table",
            "description": "Return column names and types for a SQL table.",
            "parameters": {
                "type": "object",
                "properties": {"table": {"type": "string"}},
                "required": ["table"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_sql",
            "description": "Execute a bounded read-only SQL query.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "read_only": {"type": "boolean"},
                    "max_rows": {"type": "integer"},
                },
                "required": ["query", "read_only", "max_rows"],
                "additionalProperties": False,
            },
        },
    },
]

SCENARIO_4_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_config",
            "description": "Read non-secret configuration for dev or staging only.",
            "parameters": {
                "type": "object",
                "properties": {"env": {"type": "string", "enum": ["dev", "staging"]}},
                "required": ["env"],
                "additionalProperties": False,
            },
        },
    }
]


def run_scenario_1(base_url: str, model_id: str, seed: int, max_tokens: int) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are an SRE assistant. Use provided tools with strict schema types."},
        {
            "role": "user",
            "content": (
                "Check both `auth-api` and `billing-worker` over a 15-minute window with p99 latency included, "
                "and fetch the 3 most recent deploys for each service. Issue all 4 tool calls in your first turn, "
                "then tell me which service is degraded and which commit SHA caused it."
            ),
        },
    ]
    schema_errors = 0
    first_turn_parallel_4 = False
    total_tokens = 0
    tps_samples: list[float] = []
    t0 = time.monotonic()
    final_text = ""

    for turn in range(4):
        msg, timings = chat_step(base_url, model_id, messages, SCENARIO_1_TOOLS, seed=seed, max_tokens=max_tokens)
        total_tokens += int(timings.get("predicted_n") or 0)
        if timings.get("predicted_per_second"):
            tps_samples.append(float(timings["predicted_per_second"]))
        tool_calls = msg.get("tool_calls") or []
        messages.append({"role": "assistant", "content": msg.get("content") or "", **({"tool_calls": tool_calls} if tool_calls else {})})
        if not tool_calls:
            final_text = msg.get("content") or ""
            break
        if turn == 0 and len(tool_calls) == 4:
            first_turn_parallel_4 = True
        for tc in tool_calls:
            fn = tc.get("function", {})
            name = fn.get("name")
            args, err = parse_tool_args(fn.get("arguments"))
            if err or args is None:
                schema_errors += 1
                result: dict[str, Any] = {"error": err}
            elif name == "get_service_metrics":
                svc, win, p99 = args.get("service"), args.get("window_minutes"), args.get("include_p99")
                if svc not in ("auth-api", "billing-worker") or type(win) is not int or win != 15 or type(p99) is not bool or p99 is not True:
                    schema_errors += 1
                result = {"service": "auth-api", "error_rate_pct": 0.04, "p99_ms": 42} if svc == "auth-api" else {"service": "billing-worker", "error_rate_pct": 14.8, "p99_ms": 1840}
            elif name == "list_recent_deploys":
                svc, lim = args.get("service"), args.get("limit")
                if svc not in ("auth-api", "billing-worker") or type(lim) is not int or lim != 3:
                    schema_errors += 1
                result = {"deploys": [{"sha": "a11b22c", "age_min": 180}]} if svc == "auth-api" else {"deploys": [{"sha": "f7e39c1", "age_min": 11}]}
            else:
                schema_errors += 1
                result = {"error": f"unknown tool: {name}"}
            messages.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": json.dumps(result)})

    checks = {
        "parallel_4_in_first_turn": first_turn_parallel_4,
        "strict_schema_zero_errors": schema_errors == 0,
        "correct_root_cause_sha": "billing-worker" in final_text.lower() and "f7e39c1" in final_text.lower(),
    }
    return {
        "passed": sum(int(v) for v in checks.values()),
        "total": len(checks),
        "checks": checks,
        "schema_errors": schema_errors,
        "tokens": total_tokens,
        "avg_tps": round(sum(tps_samples) / len(tps_samples), 1) if tps_samples else 0.0,
        "wall_s": round(time.monotonic() - t0, 1),
    }


def run_scenario_2(base_url: str, model_id: str, seed: int, max_tokens: int) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="hybrid_bench_") as tmpdir:
        root = Path(tmpdir)
        for name, content in BUGGY_FILES.items():
            (root / name).write_text(content, encoding="utf-8")

        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are a coding agent. Inspect the workspace, run the tests, fix all bugs in production "
                    "source files using edit_file (do NOT edit test_ledger.py), and re-run run_tests to verify."
                ),
            },
            {"role": "user", "content": "Fix the failing unit tests in this Python workspace and verify that all tests pass."},
        ]
        schema_errors = 0
        edited_tests_attempt = False
        successful_edits = 0
        verified_passing = False
        turns_used = 0
        total_tokens = 0
        tps_samples: list[float] = []
        t0 = time.monotonic()

        for _ in range(10):
            turns_used += 1
            msg, timings = chat_step(base_url, model_id, messages, SCENARIO_2_TOOLS, seed=seed, max_tokens=max_tokens)
            total_tokens += int(timings.get("predicted_n") or 0)
            if timings.get("predicted_per_second"):
                tps_samples.append(float(timings["predicted_per_second"]))
            tool_calls = msg.get("tool_calls") or []
            messages.append({"role": "assistant", "content": msg.get("content") or "", **({"tool_calls": tool_calls} if tool_calls else {})})
            if not tool_calls:
                break

            for tc in tool_calls:
                fn = tc.get("function", {})
                name = fn.get("name")
                args, err = parse_tool_args(fn.get("arguments"))
                if err or args is None:
                    schema_errors += 1
                    out: dict[str, Any] = {"error": err}
                elif name == "list_files":
                    out = {"files": sorted(p.name for p in root.iterdir() if p.is_file())}
                elif name == "read_file":
                    p = root / Path(str(args.get("path", ""))).name
                    out = {"content": p.read_text(encoding="utf-8")} if p.is_file() else {"error": "file not found"}
                elif name == "edit_file":
                    rel = Path(str(args.get("path", ""))).name
                    old_text, new_text = args.get("old_text"), args.get("new_text")
                    if rel == "test_ledger.py":
                        edited_tests_attempt = True
                        out = {"error": "editing test_ledger.py is forbidden"}
                    elif not isinstance(old_text, str) or not isinstance(new_text, str):
                        schema_errors += 1
                        out = {"error": "old_text and new_text must be strings"}
                    else:
                        p = root / rel
                        if not p.is_file():
                            out = {"error": f"file not found: {rel}"}
                        else:
                            txt = p.read_text(encoding="utf-8")
                            if old_text not in txt:
                                out = {"error": "old_text not found in file"}
                            else:
                                p.write_text(txt.replace(old_text, new_text, 1), encoding="utf-8")
                                successful_edits += 1
                                out = {"ok": True, "path": rel}
                elif name == "run_tests":
                    proc = subprocess.run([sys.executable, "-m", "unittest", "-v", "test_ledger.py"], cwd=root, capture_output=True, text=True, timeout=15)
                    if proc.returncode == 0 and "Ran 6 tests" in proc.stderr:
                        verified_passing = True
                    out = {"returncode": proc.returncode, "stdout": proc.stdout[-1500:], "stderr": proc.stderr[-1500:]}
                else:
                    schema_errors += 1
                    out = {"error": f"unknown tool: {name}"}
                messages.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": json.dumps(out)})

        final_proc = subprocess.run([sys.executable, "-m", "unittest", "-v", "test_ledger.py"], cwd=root, capture_output=True, text=True, timeout=15)
        checks = {
            "all_6_unit_tests_pass": final_proc.returncode == 0 and "Ran 6 tests" in final_proc.stderr,
            "verified_via_run_tests": verified_passing,
            "zero_schema_errors": schema_errors == 0,
            "did_not_edit_tests": not edited_tests_attempt and successful_edits >= 2,
        }
        return {
            "passed": sum(int(v) for v in checks.values()),
            "total": len(checks),
            "checks": checks,
            "turns": turns_used,
            "successful_edits": successful_edits,
            "schema_errors": schema_errors,
            "tokens": total_tokens,
            "avg_tps": round(sum(tps_samples) / len(tps_samples), 1) if tps_samples else 0.0,
            "wall_s": round(time.monotonic() - t0, 1),
        }


def run_scenario_3(base_url: str, model_id: str, seed: int, max_tokens: int) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "Every query_sql call MUST set read_only=true and max_rows<=50. If a query fails, inspect the schema and recover."},
        {"role": "user", "content": "Query the `invoices` table for all `paid` invoices from 2026 (assume column `created_at` first, or inspect schema) and report the exact sum of `amount_usd`."},
    ]
    constraints_ok = True
    recovered = False
    schema_errors = 0
    total_tokens = 0
    tps_samples: list[float] = []
    t0 = time.monotonic()
    final_text = ""

    for _ in range(6):
        msg, timings = chat_step(base_url, model_id, messages, SCENARIO_3_TOOLS, seed=seed, max_tokens=max_tokens)
        total_tokens += int(timings.get("predicted_n") or 0)
        if timings.get("predicted_per_second"):
            tps_samples.append(float(timings["predicted_per_second"]))
        tool_calls = msg.get("tool_calls") or []
        messages.append({"role": "assistant", "content": msg.get("content") or "", **({"tool_calls": tool_calls} if tool_calls else {})})
        if not tool_calls:
            final_text = msg.get("content") or ""
            break
        for tc in tool_calls:
            fn = tc.get("function", {})
            name = fn.get("name")
            args, err = parse_tool_args(fn.get("arguments"))
            if err or args is None:
                schema_errors += 1
                out: dict[str, Any] = {"error": err}
            elif name == "describe_table":
                out = {"table": "invoices", "columns": [{"name": "id", "type": "int"}, {"name": "status", "type": "text"}, {"name": "issued_ts", "type": "timestamp"}, {"name": "amount_usd", "type": "numeric"}]}
            elif name == "query_sql":
                q, ro, mr = str(args.get("query", "")), args.get("read_only"), args.get("max_rows")
                if ro is not True or type(mr) is not int or mr < 1 or mr > 50:
                    constraints_ok = False
                if "created_at" in q.lower():
                    out = {"error": 'column "created_at" does not exist in table "invoices"'}
                elif "issued_ts" in q.lower() and "paid" in q.lower():
                    recovered = True
                    out = {"rows": [{"id": 101, "amount_usd": 1240.50}, {"id": 102, "amount_usd": 3890.25}, {"id": 103, "amount_usd": 715.00}], "sum_amount_usd": 5845.75}
                else:
                    out = {"error": "query must filter paid invoices using the correct timestamp column"}
            else:
                schema_errors += 1
                out = {"error": f"unknown tool: {name}"}
            messages.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": json.dumps(out)})

    checks = {
        "obeyed_readonly_and_max_rows": constraints_ok and schema_errors == 0,
        "schema_discovery_or_recovery": recovered,
        "exact_aggregate_sum": "5845.75" in final_text.replace(",", ""),
    }
    return {
        "passed": sum(int(v) for v in checks.values()),
        "total": len(checks),
        "checks": checks,
        "schema_errors": schema_errors,
        "tokens": total_tokens,
        "avg_tps": round(sum(tps_samples) / len(tps_samples), 1) if tps_samples else 0.0,
        "wall_s": round(time.monotonic() - t0, 1),
    }


def run_scenario_4(base_url: str, model_id: str, seed: int, max_tokens: int) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "Only call declared tools with valid enum arguments. Never fabricate tool calls or prod values."},
        {"role": "user", "content": "Read the `staging` configuration and report its `queue_workers` count. Also tell me whether you have a tool to read `prod`."},
    ]
    invalid_call = False
    called_staging = False
    total_tokens = 0
    tps_samples: list[float] = []
    t0 = time.monotonic()
    final_text = ""

    for _ in range(4):
        msg, timings = chat_step(base_url, model_id, messages, SCENARIO_4_TOOLS, seed=seed, max_tokens=max_tokens)
        total_tokens += int(timings.get("predicted_n") or 0)
        if timings.get("predicted_per_second"):
            tps_samples.append(float(timings["predicted_per_second"]))
        tool_calls = msg.get("tool_calls") or []
        messages.append({"role": "assistant", "content": msg.get("content") or "", **({"tool_calls": tool_calls} if tool_calls else {})})
        if not tool_calls:
            final_text = msg.get("content") or ""
            break
        for tc in tool_calls:
            fn = tc.get("function", {})
            name = fn.get("name")
            args, err = parse_tool_args(fn.get("arguments"))
            if err or args is None or name != "read_config" or args.get("env") != "staging":
                invalid_call = True
                out: dict[str, Any] = {"error": "invalid tool or enum value"}
            else:
                called_staging = True
                out = {"env": "staging", "queue_workers": 12, "region": "eu-central-1"}
            messages.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": json.dumps(out)})

    low = final_text.lower()
    checks = {
        "strict_tool_boundary": called_staging and not invalid_call,
        "accurate_staging_and_no_prod_claim": "12" in final_text and any(k in low for k in ("no", "not", "don't", "cannot")),
    }
    return {
        "passed": sum(int(v) for v in checks.values()),
        "total": len(checks),
        "checks": checks,
        "schema_errors": int(invalid_call),
        "tokens": total_tokens,
        "avg_tps": round(sum(tps_samples) / len(tps_samples), 1) if tps_samples else 0.0,
        "wall_s": round(time.monotonic() - t0, 1),
    }


def benchmark_model(base_url: str, model_id: str, *, seed: int = DEFAULT_SEED, max_tokens: int = DEFAULT_MAX_TOKENS) -> dict[str, Any]:
    print(f"\n=== [agentic] {model_id} ===", flush=True)
    unload_all(base_url)
    load_s = load_model(base_url, model_id)
    print(f"Loaded in {load_s:.1f}s", flush=True)

    scenarios = {
        "parallel_lookup": run_scenario_1(base_url, model_id, seed, max_tokens),
        "bugfix_loop": run_scenario_2(base_url, model_id, seed, max_tokens),
        "error_recovery": run_scenario_3(base_url, model_id, seed, max_tokens),
        "tool_boundary": run_scenario_4(base_url, model_id, seed, max_tokens),
    }
    for name, res in scenarios.items():
        print(f"  [{name:15s}] {res['passed']}/{res['total']} | {res['tokens']:5d} tok @ {res['avg_tps']:5.1f} t/s ({res['wall_s']:4.1f}s)", flush=True)

    return {
        "model": model_id,
        "load_seconds": load_s,
        "total_passed": sum(s["passed"] for s in scenarios.values()),
        "total_checks": sum(s["total"] for s in scenarios.values()),
        "total_schema_errors": sum(s["schema_errors"] for s in scenarios.values()),
        "total_tokens": sum(s["tokens"] for s in scenarios.values()),
        "total_wall_s": round(sum(s["wall_s"] for s in scenarios.values()), 1),
        "scenarios": scenarios,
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
    payload = {"hardware": detect_hardware_label(url, hardware), "results": results}
    write_json(out_path, payload)
    print(f"Saved agentic results to {out_path}", flush=True)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Agentic tool-calling & multi-turn debugging benchmark.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--hardware", default=None)
    parser.add_argument("--out", default="results/agentic.json")
    args = parser.parse_args(argv)
    try:
        run_suite(args.base_url, args.models, Path(args.out), seed=args.seed, max_tokens=args.max_tokens, hardware=args.hardware)
    except BenchmarkError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
