"""Long-context scaling (8K -> 110K+) and multi-needle codebase retrieval benchmark."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

from benchmarks.common import (
    DEFAULT_BASE_URL,
    DEFAULT_SEED,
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

DEFAULT_TARGETS_K = [8, 32, 64, 110]
DEFAULT_MAX_TOKENS = 4096
REQUEST_TIMEOUT_SECONDS = 600

NEEDLE_EARLY_CODE = "CB-7492-NORTH"
NEEDLE_EARLY_LIMIT = 17
NEEDLE_MID_PREFIX = "OVRD-K9X4"
NEEDLE_MID_BUG_TOKEN = "latencyMs < MAX_LATENCY_MS"
NEEDLE_LATE_SHARD = "SHARD-EU-8841"


def make_filler_module(idx: int) -> str:
    region = ("us-east", "eu-west", "ap-south", "us-west")[idx % 4]
    port = 7000 + (idx % 900)
    timeout_ms = 250 + (idx * 37) % 1500
    retries = 1 + (idx % 4)
    return (
        f"// File: services/svc_{idx:04d}/handler.ts\n"
        f"export interface ServiceConfig_{idx:04d} {{\n"
        f"  readonly serviceId: string;\n"
        f"  readonly region: string;\n"
        f"  readonly port: number;\n"
        f"  readonly timeoutMs: number;\n"
        f"  readonly maxRetries: number;\n"
        f"}}\n"
        f"export const CONFIG_{idx:04d}: ServiceConfig_{idx:04d} = {{\n"
        f"  serviceId: 'svc-{idx:04d}',\n"
        f"  region: '{region}',\n"
        f"  port: {port},\n"
        f"  timeoutMs: {timeout_ms},\n"
        f"  maxRetries: {retries},\n"
        f"}};\n"
        f"export function evaluateBatch_{idx:04d}(samples: number[], scale = {(idx % 9) + 1}): number {{\n"
        f"  let acc = 0;\n"
        f"  for (let i = 0; i < samples.length; i++) {{\n"
        f"    const delta = (samples[i] - {idx % 13}) * scale;\n"
        f"    acc += delta > {timeout_ms} ? {timeout_ms} : delta;\n"
        f"  }}\n"
        f"  return samples.length > 0 ? acc / samples.length : 0;\n"
        f"}}\n"
    )


def build_codebase_prompt(target_tokens: int) -> str:
    approx_tokens_per_module = 235
    num_modules = max(18, int((target_tokens - 550) / approx_tokens_per_module))
    pos_early = max(2, int(num_modules * 0.18))
    pos_mid = max(pos_early + 2, int(num_modules * 0.52))
    pos_late = max(pos_mid + 2, int(num_modules * 0.86))

    early_needle = (
        "// File: services/billing_settlement_v4/circuit_breaker.ts\n"
        f"export const FALLBACK_REGION_CODE = '{NEEDLE_EARLY_CODE}';\n"
        f"export const CIRCUIT_BREAKER_THRESHOLD = {NEEDLE_EARLY_LIMIT};\n"
        "export function shouldTripSettlementBreaker(consecutiveFailures: number): boolean {\n"
        "  return consecutiveFailures >= CIRCUIT_BREAKER_THRESHOLD;\n"
        "}\n"
    )
    mid_needle = (
        "// File: services/gateway_health_probe/probe.ts\n"
        f"export const OVERRIDE_TOKEN_PREFIX = '{NEEDLE_MID_PREFIX}';\n"
        "export const MAX_LATENCY_MS = 450;\n"
        "// NOTE: Health check should trip the breaker ONLY when latency exceeds MAX_LATENCY_MS.\n"
        "export function isProbeUnhealthy(latencyMs: number): boolean {\n"
        f"  if ({NEEDLE_MID_BUG_TOKEN}) {{\n"
        "    return true;\n"
        "  }\n"
        "  return false;\n"
        "}\n"
    )
    late_needle = (
        "// File: services/ledger_reconcile/routing.ts\n"
        f"export const SHARD_ROUTING_KEY = '{NEEDLE_LATE_SHARD}';\n"
        "export function resolveReconcileShard(tenantId: string): string {\n"
        "  return `${SHARD_ROUTING_KEY}:${tenantId}`;\n"
        "}\n"
    )

    chunks: list[str] = []
    for i in range(num_modules):
        if i == pos_early:
            chunks.append(early_needle)
        elif i == pos_mid:
            chunks.append(mid_needle)
        elif i == pos_late:
            chunks.append(late_needle)
        chunks.append(make_filler_module(i))

    repo_dump = "\n".join(chunks)
    return (
        "You are auditing a TypeScript monorepo dump. Read all files carefully and extract the exact facts below.\n\n"
        "```ts\n"
        f"{repo_dump}\n"
        "```\n\n"
        "Answer ONLY with a single JSON object (no markdown prose outside the JSON) matching this exact schema:\n"
        "{\n"
        '  "fallback_region_code": "<exact string from billing_settlement_v4>",\n'
        '  "circuit_breaker_threshold": <integer from billing_settlement_v4>,\n'
        '  "override_token_prefix": "<exact string from gateway_health_probe>",\n'
        '  "probe_bug_inverted_operator": <true if isProbeUnhealthy uses < instead of >, else false>,\n'
        '  "shard_routing_key": "<exact string from ledger_reconcile>"\n'
        "}\n"
    )


def score_response(content: str) -> dict[str, Any]:
    parsed = extract_json_object(content)
    if parsed is None:
        return {
            "json_valid": False,
            "early_ok": False,
            "mid_ok": False,
            "late_ok": False,
            "needles_passed": 0,
            "needles_total": 3,
        }
    early_ok = (
        parsed.get("fallback_region_code") == NEEDLE_EARLY_CODE
        and parsed.get("circuit_breaker_threshold") == NEEDLE_EARLY_LIMIT
    )
    mid_ok = (
        parsed.get("override_token_prefix") == NEEDLE_MID_PREFIX
        and parsed.get("probe_bug_inverted_operator") is True
    )
    late_ok = parsed.get("shard_routing_key") == NEEDLE_LATE_SHARD
    return {
        "json_valid": True,
        "early_ok": early_ok,
        "mid_ok": mid_ok,
        "late_ok": late_ok,
        "needles_passed": int(early_ok) + int(mid_ok) + int(late_ok),
        "needles_total": 3,
    }


def benchmark_model(
    base_url: str,
    model_id: str,
    targets_k: list[int],
    *,
    seed: int = DEFAULT_SEED,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> dict[str, Any]:
    print(f"\n=== [context] {model_id} ===", flush=True)
    unload_all(base_url)
    load_s = load_model(base_url, model_id)
    print(f"Loaded in {load_s:.1f}s", flush=True)

    tiers: list[dict[str, Any]] = []
    for target_k in targets_k:
        prompt = build_codebase_prompt(target_k * 1024)
        t0 = time.monotonic()
        resp = http_json(
            base_url,
            "/v1/chat/completions",
            method="POST",
            body={
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "seed": seed,
                "cache_prompt": False,
            },
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        wall_s = time.monotonic() - t0
        choice = resp["choices"][0]
        content = choice["message"].get("content") or ""
        timings = resp.get("timings", {})
        score = score_response(content)
        prompt_n = int(timings.get("prompt_n") or 0)
        prompt_ms = float(timings.get("prompt_ms") or 0.0)
        prompt_tps = round(float(timings.get("prompt_per_second") or 0.0), 1)
        decode_n = int(timings.get("predicted_n") or 0)
        decode_tps = round(float(timings.get("predicted_per_second") or 0.0), 1)
        mtp_pct = mtp_acceptance_pct(timings)

        entry = {
            "target_k": target_k,
            "prompt_tokens": prompt_n,
            "prefill_s": round(prompt_ms / 1000.0, 2),
            "prefill_tps": prompt_tps,
            "decode_tokens": decode_n,
            "decode_tps": decode_tps,
            "mtp_acceptance_pct": mtp_pct,
            "wall_s": round(wall_s, 1),
            "finish_reason": choice.get("finish_reason"),
            **score,
        }
        tiers.append(entry)
        print(
            f"  [{target_k:3d}K | {prompt_n:6d} tok] prefill {prompt_tps:7.1f} t/s ({entry['prefill_s']:5.1f}s) | "
            f"decode {decode_tps:5.1f} t/s (MTP {mtp_pct:4.1f}%) | needles {score['needles_passed']}/3",
            flush=True,
        )

    return {
        "model": model_id,
        "load_seconds": load_s,
        "total_needles_passed": sum(t["needles_passed"] for t in tiers),
        "total_needles": sum(t["needles_total"] for t in tiers),
        "tiers": tiers,
    }


def run_suite(
    base_url: str,
    models: list[str],
    out_path: Path,
    *,
    targets_k: list[int] | None = None,
    seed: int = DEFAULT_SEED,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    kv_cache: str = "q8_0",
    hardware: str | None = None,
) -> dict[str, Any]:
    url = normalize_url(base_url)
    tiers_list = targets_k or DEFAULT_TARGETS_K
    results = [benchmark_model(url, m, tiers_list, seed=seed, max_tokens=max_tokens) for m in models]
    payload = {
        "hardware": detect_hardware_label(url, hardware),
        "kv_cache": kv_cache,
        "results": results,
    }
    write_json(out_path, payload)
    print(f"Saved context results to {out_path}", flush=True)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Long-context scaling and multi-needle retrieval benchmark.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--targets-k", nargs="+", type=int, default=DEFAULT_TARGETS_K)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--kv-cache", default="q8_0")
    parser.add_argument("--hardware", default=None)
    parser.add_argument("--out", default="results/context.json")
    args = parser.parse_args(argv)
    try:
        run_suite(
            args.base_url,
            args.models,
            Path(args.out),
            targets_k=args.targets_k,
            seed=args.seed,
            max_tokens=args.max_tokens,
            kv_cache=args.kv_cache,
            hardware=args.hardware,
        )
    except BenchmarkError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
