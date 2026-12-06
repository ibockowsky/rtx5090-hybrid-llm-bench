"""Harbor + terminus-2 Terminal-Bench 2.0 runner and normalized JSON exporter."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from benchmarks.common import DEFAULT_BASE_URL, detect_hardware_label, normalize_url, write_json


def _parse_ts(raw: str | None) -> datetime | None:
    if not raw:
        return None
    return datetime.fromisoformat(raw.replace("Z", "+00:00"))


def export_harbor_job(
    job_dir: Path,
    *,
    model_id: str,
    dataset: str,
    hardware: str,
    config_note: str = "",
) -> dict[str, Any]:
    tasks: list[dict[str, Any]] = []
    for trial_dir in sorted(p for p in job_dir.iterdir() if p.is_dir()):
        res_file = trial_dir / "result.json"
        if not res_file.is_file():
            continue
        r = json.loads(res_file.read_text(encoding="utf-8"))
        task_name = r.get("task_name") or trial_dir.name.split("__")[0]
        reward = float((r.get("verifier_result") or {}).get("rewards", {}).get("reward", 0.0))
        exc = (r.get("exception_info") or {}).get("exception_type")
        agent_res = r.get("agent_result") or {}
        in_tok = int(agent_res.get("n_input_tokens") or 0)
        cache_tok = int(agent_res.get("n_cache_tokens") or 0)
        out_tok = int(agent_res.get("n_output_tokens") or 0)
        ae = r.get("agent_execution") or {}
        t0, t1 = _parse_ts(ae.get("started_at")), _parse_ts(ae.get("finished_at"))
        dur_s = round((t1 - t0).total_seconds(), 1) if (t0 and t1) else 0.0
        traj_file = trial_dir / "agent" / "trajectory.json"
        steps = 0
        if traj_file.is_file():
            steps = len(json.loads(traj_file.read_text(encoding="utf-8")).get("steps", []))
        tasks.append(
            {
                "task": task_name,
                "passed": reward >= 1.0,
                "reward": reward,
                "exception": exc,
                "steps": steps,
                "duration_s": dur_s,
                "input_tokens": in_tok,
                "cache_tokens": cache_tok,
                "output_tokens": out_tok,
            }
        )

    tasks.sort(key=lambda x: (not x["passed"], x["exception"] is not None, x["task"]))
    passed = sum(1 for t in tasks if t["passed"])
    total = len(tasks)
    tot_in = sum(t["input_tokens"] for t in tasks)
    tot_cache = sum(t["cache_tokens"] for t in tasks)
    tot_out = sum(t["output_tokens"] for t in tasks)
    return {
        "hardware": hardware,
        "dataset": dataset,
        "harness": "harbor · terminus-2",
        "model": model_id,
        "config": config_note,
        "passed": passed,
        "total": total,
        "pass_rate_pct": round((passed / total * 100.0) if total else 0.0, 1),
        "total_input_tokens": tot_in,
        "total_cache_tokens": tot_cache,
        "prompt_cache_hit_pct": round((tot_cache / tot_in * 100.0) if tot_in else 0.0, 1),
        "total_output_tokens": tot_out,
        "tasks": tasks,
    }


def run_harbor_pilot(
    *,
    base_url: str,
    model_id: str,
    dataset: str,
    jobs_dir: Path,
    job_name: str,
    out_path: Path,
    n_concurrent: int = 2,
    timeout_multiplier: float = 1.5,
    max_input_tokens: int = 131072,
    max_output_tokens: int = 16384,
    hardware: str | None = None,
) -> dict[str, Any]:
    url = normalize_url(base_url)
    jobs_dir.mkdir(parents=True, exist_ok=True)
    model_info = json.dumps(
        {
            "max_input_tokens": max_input_tokens,
            "max_output_tokens": max_output_tokens,
            "input_cost_per_token": 0,
            "output_cost_per_token": 0,
        }
    )
    cmd = [
        "harbor",
        "run",
        "--dataset",
        dataset,
        "--agent",
        "terminus-2",
        "--model",
        f"openai/{model_id}",
        "--base-url",
        f"{url}/v1",
        "--ak",
        f"model_info={model_info}",
        "--agent-timeout-multiplier",
        str(timeout_multiplier),
        "--n-concurrent",
        str(n_concurrent),
        "--job-name",
        job_name,
        "--jobs-dir",
        str(jobs_dir),
        "--yes",
    ]
    env = {**os.environ, "OPENAI_API_KEY": os.environ.get("OPENAI_API_KEY", "local-llama")}
    subprocess.run(cmd, env=env, check=True)
    payload = export_harbor_job(
        jobs_dir / job_name,
        model_id=model_id,
        dataset=dataset,
        hardware=detect_hardware_label(url, hardware),
        config_note=f"agent-timeout-multiplier={timeout_multiplier} · n-concurrent={n_concurrent}",
    )
    write_json(out_path, payload)
    print(f"Saved Terminal-Bench results to {out_path}", flush=True)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run or export Harbor Terminal-Bench 2.0 results.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", default="terminal-bench-sample@2.0")
    parser.add_argument("--jobs-dir", default="results/harbor-jobs")
    parser.add_argument("--job-name", default="tb2-pilot")
    parser.add_argument("--export-only", default=None, help="Existing Harbor job directory to export without re-running")
    parser.add_argument("--n-concurrent", type=int, default=2)
    parser.add_argument("--timeout-multiplier", type=float, default=1.5)
    parser.add_argument("--hardware", default=None)
    parser.add_argument("--out", default="results/terminal_bench.json")
    args = parser.parse_args(argv)

    if args.export_only:
        payload = export_harbor_job(
            Path(args.export_only),
            model_id=args.model,
            dataset=args.dataset,
            hardware=detect_hardware_label(normalize_url(args.base_url), args.hardware),
        )
        write_json(Path(args.out), payload)
        print(f"Exported Terminal-Bench results to {args.out}")
        return 0

    run_harbor_pilot(
        base_url=args.base_url,
        model_id=args.model,
        dataset=args.dataset,
        jobs_dir=Path(args.jobs_dir),
        job_name=args.job_name,
        out_path=Path(args.out),
        n_concurrent=args.n_concurrent,
        timeout_multiplier=args.timeout_multiplier,
        hardware=args.hardware,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
