"""Cold/warm MoE-cache decode, speculative draft acceptance, 5.5K prefill, and VRAM benchmark."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from benchmarks.common import (
    DEFAULT_BASE_URL,
    DEFAULT_SEED,
    BenchmarkError,
    detect_hardware_label,
    http_json,
    load_model,
    mtp_acceptance_pct,
    normalize_url,
    query_vram_mib,
    unload_all,
    write_json,
)

PREFILL_CODE_BLOCK = "\n".join(
    [
        f"export function computeMetric_{i}(xs: number[], factor = {i % 7 + 1}): "
        f"{{ sum: number; avg: number; max: number }} {{"
        f" let sum = 0, max = -Infinity;"
        f" for (const x of xs) {{ const v = x * factor; sum += v; if (v > max) max = v; }}"
        f" return {{ sum, avg: xs.length ? sum / xs.length : 0, max }}; }}"
        for i in range(60)
    ]
)

PREFILL_PROMPT = (
    "Read the TypeScript functions below and reply ONLY with the highest function index number.\n\n"
    f"```ts\n{PREFILL_CODE_BLOCK}\n```"
)

DECODE_PROMPT = (
    "Write a TypeScript AsyncSemaphore class with acquire(), release(), and "
    "withPermit<T>(fn: () => Promise<T>): Promise<T>, handling FIFO fairness and "
    "exceptions safely. Keep explanation brief."
)


def run_completion(
    base_url: str,
    model_id: str,
    prompt: str,
    *,
    max_tokens: int,
    seed: int,
    cache_prompt: bool,
) -> dict[str, Any]:
    resp = http_json(
        base_url,
        "/v1/chat/completions",
        method="POST",
        body={
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "seed": seed,
            "cache_prompt": cache_prompt,
        },
    )
    timings = resp.get("timings", {})
    return {
        "prompt_tokens": int(timings.get("prompt_n") or 0),
        "prompt_tps": round(float(timings.get("prompt_per_second") or 0.0), 1),
        "decode_tokens": int(timings.get("predicted_n") or 0),
        "decode_tps": round(float(timings.get("predicted_per_second") or 0.0), 1),
        "mtp_acceptance_pct": mtp_acceptance_pct(timings),
    }


def benchmark_model(
    base_url: str,
    model_id: str,
    *,
    seed: int = DEFAULT_SEED,
    vram_cmd: str | None = None,
) -> dict[str, Any]:
    print(f"\n=== [speed] {model_id} ===", flush=True)
    unload_all(base_url)
    load_s = load_model(base_url, model_id)
    print(f"Loaded in {load_s:.1f}s", flush=True)

    cold = run_completion(base_url, model_id, DECODE_PROMPT, max_tokens=512, seed=seed, cache_prompt=False)
    warm1 = run_completion(base_url, model_id, DECODE_PROMPT, max_tokens=512, seed=seed + 1, cache_prompt=False)
    warm2 = run_completion(base_url, model_id, DECODE_PROMPT, max_tokens=512, seed=seed + 2, cache_prompt=False)
    prefill = run_completion(base_url, model_id, PREFILL_PROMPT, max_tokens=64, seed=seed, cache_prompt=False)
    vram_used, vram_total = query_vram_mib(vram_cmd)

    warm_best = max(warm1["decode_tps"], warm2["decode_tps"])
    mtp_pct = warm2["mtp_acceptance_pct"] if warm2["decode_tps"] >= warm1["decode_tps"] else warm1["mtp_acceptance_pct"]

    vram_str = f"{vram_used}/{vram_total} MiB" if vram_used is not None else "n/a"
    print(
        f"  cold={cold['decode_tps']:5.1f} t/s | warm={warm_best:5.1f} t/s (MTP {mtp_pct:4.1f}%) | "
        f"prefill ({prefill['prompt_tokens']} tok)={prefill['prompt_tps']:6.1f} t/s | VRAM={vram_str}",
        flush=True,
    )
    return {
        "model": model_id,
        "load_seconds": load_s,
        "decode_cold_tps": cold["decode_tps"],
        "decode_warm1_tps": warm1["decode_tps"],
        "decode_warm2_tps": warm2["decode_tps"],
        "decode_warm_tps": warm_best,
        "mtp_acceptance_pct": mtp_pct,
        "prefill_tokens": prefill["prompt_tokens"],
        "prefill_tps": prefill["prompt_tps"],
        "vram_used_mib": vram_used,
        "vram_total_mib": vram_total,
    }


def run_suite(
    base_url: str,
    models: list[str],
    out_path: Path,
    *,
    seed: int = DEFAULT_SEED,
    vram_cmd: str | None = None,
    hardware: str | None = None,
) -> dict[str, Any]:
    url = normalize_url(base_url)
    results = [benchmark_model(url, m, seed=seed, vram_cmd=vram_cmd) for m in models]
    payload = {
        "hardware": detect_hardware_label(url, hardware),
        "results": results,
    }
    write_json(out_path, payload)
    print(f"Saved speed results to {out_path}", flush=True)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark cold/warm decode, MTP, prefill, and VRAM.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--vram-cmd", default=None)
    parser.add_argument("--hardware", default=None)
    parser.add_argument("--out", default="results/speed.json")
    args = parser.parse_args(argv)
    try:
        run_suite(args.base_url, args.models, Path(args.out), seed=args.seed, vram_cmd=args.vram_cmd, hardware=args.hardware)
    except BenchmarkError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
