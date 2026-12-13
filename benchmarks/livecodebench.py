"""Official LiveCodeBench v6 (code_generation_lite) benchmark runner against OpenAI-compatible endpoints."""

from __future__ import annotations

import argparse
import base64
import json
import pickle
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
import zlib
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

LCB_V6_URL = "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/test6.jsonl"
DEFAULT_CACHE_PATH = Path("/tmp/lcb_test6.jsonl")
DEFAULT_MAX_TOKENS = 8192
TEST_TIMEOUT_SECONDS = 3.0

CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

FUNCTIONAL_PREAMBLE = """
import sys, math, heapq, bisect, itertools, functools, collections, string, re, json
from collections import Counter, defaultdict, deque, OrderedDict
from functools import lru_cache, cache, cmp_to_key, reduce
from itertools import accumulate, combinations, permutations, product, groupby, zip_longest
from typing import List, Optional, Tuple, Dict, Set, Any
from math import gcd, lcm, inf, isqrt, comb, perm, ceil, floor, log2, sqrt
sys.setrecursionlimit(100000)
"""


def load_lcb_rows(cache_path: Path = DEFAULT_CACHE_PATH) -> list[dict[str, Any]]:
    if not cache_path.is_file():
        req = urllib.request.Request(LCB_V6_URL, headers={"User-Agent": "rtx5090-bench/1.0"})
        raw = urllib.request.urlopen(req, timeout=60).read().decode("utf-8")
        cache_path.write_text(raw, encoding="utf-8")
    return [json.loads(line) for line in cache_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def decode_tests(raw: str) -> list[dict[str, Any]]:
    try:
        return json.loads(raw)
    except Exception:
        return json.loads(pickle.loads(zlib.decompress(base64.b64decode(raw.encode("utf-8")))))


def select_stratified(
    rows: list[dict[str, Any]],
    *,
    n_easy: int = 6,
    n_medium: int = 12,
    n_hard: int = 12,
) -> list[dict[str, Any]]:
    """Deterministic stratified sample mixing AtCoder (stdin) and LeetCode (functional)."""
    selected: list[dict[str, Any]] = []
    for diff, target in (("easy", n_easy), ("medium", n_medium), ("hard", n_hard)):
        pool = [r for r in rows if r.get("difficulty") == diff]
        lc = [r for r in pool if r.get("platform") == "leetcode"]
        ac = [r for r in pool if r.get("platform") != "leetcode"]
        picked: list[dict[str, Any]] = []
        i_lc = i_ac = 0
        while len(picked) < target and (i_lc < len(lc) or i_ac < len(ac)):
            if i_lc < len(lc) and len(picked) < target:
                picked.append(lc[i_lc])
                i_lc += 1
            if i_ac < len(ac) and len(picked) < target:
                picked.append(ac[i_ac])
                i_ac += 1
        selected.extend(picked)
    return selected


def build_prompt(row: dict[str, Any]) -> str:
    starter = (row.get("starter_code") or "").strip()
    if starter:
        return (
            "Solve the following programming problem in Python 3.\n"
            "Complete the exact starter class/function signature below and wrap your final solution "
            "in a single ```python code block with no test harness.\n\n"
            f"### Problem: {row['question_title']}\n\n"
            f"{row['question_content']}\n\n"
            f"### Starter Code\n```python\n{starter}\n```"
        )
    return (
        "Solve the following competitive programming problem in Python 3.\n"
        "Read input from standard input (stdin) and write the answer to standard output (stdout).\n"
        "Wrap your complete, runnable solution in a single ```python code block.\n\n"
        f"### Problem: {row['question_title']}\n\n"
        f"{row['question_content']}"
    )


def extract_code(text: str) -> str:
    matches = CODE_FENCE_RE.findall(text or "")
    if matches:
        return matches[-1].strip()
    return ""


def normalize_stdout(s: str) -> list[str]:
    return [line.rstrip() for line in s.strip().splitlines() if line.strip() != ""]


def grade_stdin(code: str, tests: list[dict[str, Any]]) -> tuple[bool, str, int, int]:
    passed = 0
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(code)
        script_path = Path(tmp.name)
    try:
        for idx, tc in enumerate(tests):
            try:
                proc = subprocess.run(
                    [sys.executable, str(script_path)],
                    input=str(tc["input"]),
                    text=True,
                    capture_output=True,
                    timeout=TEST_TIMEOUT_SECONDS,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return False, f"timeout_on_case_{idx}", passed, len(tests)
            if proc.returncode != 0:
                err = (proc.stderr or "").strip().splitlines()
                tail = err[-1] if err else f"rc={proc.returncode}"
                return False, f"runtime_error:{tail[:100]}", passed, len(tests)
            got = normalize_stdout(proc.stdout)
            exp = normalize_stdout(str(tc["output"]))
            if got != exp:
                return False, f"wrong_answer_case_{idx}", passed, len(tests)
            passed += 1
        return True, "passed", passed, len(tests)
    finally:
        script_path.unlink(missing_ok=True)


def grade_functional(code: str, func_name: str, tests: list[dict[str, Any]]) -> tuple[bool, str, int, int]:
    harness = f"""{FUNCTIONAL_PREAMBLE}
{code}

def __run_cases():
    cases = json.loads(sys.stdin.read())
    sol = Solution()
    fn = getattr(sol, {func_name!r})
    for idx, tc in enumerate(cases):
        raw_lines = [ln for ln in str(tc["input"]).splitlines() if ln.strip() != ""]
        args = [json.loads(ln) for ln in raw_lines]
        expected = json.loads(str(tc["output"]).strip())
        got = fn(*args)
        if got != expected:
            print(json.dumps({{"ok": False, "passed": idx, "reason": f"wrong_answer_case_{{idx}}"}}))
            return
    print(json.dumps({{"ok": True, "passed": len(cases), "reason": "passed"}}))

__run_cases()
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(harness)
        script_path = Path(tmp.name)
    try:
        try:
            proc = subprocess.run(
                [sys.executable, str(script_path)],
                input=json.dumps(tests),
                text=True,
                capture_output=True,
                timeout=max(10.0, min(30.0, TEST_TIMEOUT_SECONDS * len(tests))),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout", 0, len(tests)
        if proc.returncode != 0:
            err = (proc.stderr or "").strip().splitlines()
            tail = err[-1] if err else f"rc={proc.returncode}"
            return False, f"runtime_error:{tail[:100]}", 0, len(tests)
        out_lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
        if not out_lines:
            return False, "empty_harness_output", 0, len(tests)
        res = json.loads(out_lines[-1])
        return bool(res["ok"]), str(res["reason"]), int(res["passed"]), len(tests)
    finally:
        script_path.unlink(missing_ok=True)


def run_model(
    base_url: str,
    model_id: str,
    rows: list[dict[str, Any]],
    *,
    seed: int = DEFAULT_SEED,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = 0.0,
    top_p: float | None = None,
    presence_penalty: float | None = None,
) -> dict[str, Any]:
    print(f"\n=== [livecodebench-v6] {model_id} ({len(rows)} problems) ===", flush=True)
    unload_all(base_url)
    load_s = load_model(base_url, model_id)
    if load_s > 0:
        print(f"Loaded in {load_s:.1f}s", flush=True)

    items: list[dict[str, Any]] = []
    by_diff: dict[str, list[bool]] = {"easy": [], "medium": [], "hard": []}
    total_tok = 0
    total_wall = 0.0
    tps_samples: list[float] = []

    for idx, row in enumerate(rows, 1):
        qid = str(row["question_id"])
        diff = str(row["difficulty"])
        platform = str(row["platform"])
        pub = decode_tests(row["public_test_cases"])
        priv = decode_tests(row["private_test_cases"])
        all_tests = pub + priv
        testtype = str(all_tests[0]["testtype"]) if all_tests else "stdin"
        meta = json.loads(row["metadata"]) if isinstance(row.get("metadata"), str) and row["metadata"].strip() else (row.get("metadata") or {})
        func_name = str(meta.get("func_name") or "")

        req_body: dict[str, Any] = {
            "model": model_id,
            "messages": [{"role": "user", "content": build_prompt(row)}],
            "temperature": temperature,
            "seed": seed,
            "max_tokens": max_tokens,
            "cache_prompt": False,
        }
        if top_p is not None:
            req_body["top_p"] = top_p
        if presence_penalty is not None:
            req_body["presence_penalty"] = presence_penalty

        t0 = time.monotonic()
        resp = http_json(
            base_url,
            "/v1/chat/completions",
            method="POST",
            body=req_body,
            timeout=600,
        )
        wall_s = time.monotonic() - t0
        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        finish = str(choice.get("finish_reason") or "")
        content = str(msg.get("content") or "")
        timings = resp.get("timings") or {}
        usage = resp.get("usage") or {}
        pred_n = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
        tps = float(timings.get("predicted_per_second") or (pred_n / wall_s if wall_s > 0 and pred_n else 0.0))

        code = extract_code(content)
        if not code:
            ok, reason, n_pass, n_tot = False, f"no_code({finish})", 0, len(all_tests)
        elif testtype == "functional" and func_name:
            ok, reason, n_pass, n_tot = grade_functional(code, func_name, all_tests)
        else:
            ok, reason, n_pass, n_tot = grade_stdin(code, all_tests)

        by_diff.setdefault(diff, []).append(ok)
        total_tok += pred_n
        total_wall += wall_s
        if tps > 0:
            tps_samples.append(tps)

        mark = "PASS" if ok else "FAIL"
        print(
            f"  [{idx:02d}/{len(rows)}] {qid:10s} ({diff:6s}/{platform:8s}) {mark} "
            f"[{n_pass:2d}/{n_tot:2d}] | {pred_n:4d} tok @ {tps:5.1f} t/s ({wall_s:4.1f}s) | {reason}",
            flush=True,
        )
        items.append(
            {
                "question_id": qid,
                "difficulty": diff,
                "platform": platform,
                "passed": ok,
                "cases_passed": n_pass,
                "cases_total": n_tot,
                "reason": reason,
                "finish_reason": finish,
                "completion_tokens": pred_n,
                "decode_tps": round(tps, 1),
                "wall_s": round(wall_s, 2),
            }
        )

    passed_total = sum(1 for x in items if x["passed"])
    summary_diff = {
        k: {"passed": sum(v), "total": len(v), "pct": round(100.0 * sum(v) / len(v), 1) if v else 0.0}
        for k, v in by_diff.items()
    }
    avg_tps = round(sum(tps_samples) / len(tps_samples), 1) if tps_samples else 0.0
    print(
        f"  => SUMMARY {model_id}: {passed_total}/{len(rows)} ({100.0*passed_total/len(rows):.1f}%) | "
        f"easy {summary_diff['easy']['passed']}/{summary_diff['easy']['total']} | "
        f"med {summary_diff['medium']['passed']}/{summary_diff['medium']['total']} | "
        f"hard {summary_diff['hard']['passed']}/{summary_diff['hard']['total']} | "
        f"avg {avg_tps} t/s | wall {total_wall:.1f}s",
        flush=True,
    )
    return {
        "model": model_id,
        "load_seconds": round(load_s, 1),
        "passed": passed_total,
        "total": len(rows),
        "pass_rate_pct": round(100.0 * passed_total / len(rows), 1) if rows else 0.0,
        "by_difficulty": summary_diff,
        "avg_decode_tps": avg_tps,
        "total_completion_tokens": total_tok,
        "total_wall_s": round(total_wall, 1),
        "problems": items,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run LiveCodeBench v6 stratified coding benchmark.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--easy", type=int, default=6)
    parser.add_argument("--medium", type=int, default=12)
    parser.add_argument("--hard", type=int, default=12)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--presence-penalty", type=float, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--hardware", default="")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rows = select_stratified(load_lcb_rows(), n_easy=args.easy, n_medium=args.medium, n_hard=args.hard)
    base_url = normalize_url(args.base_url)
    results = [
        run_model(
            base_url,
            m,
            rows,
            seed=args.seed,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            presence_penalty=args.presence_penalty,
        )
        for m in args.models
    ]
    payload = {
        "suite": "livecodebench-v6",
        "dataset": "livecodebench/code_generation_lite:test6.jsonl",
        "hardware": args.hardware or detect_hardware_label(base_url),
        "temperature": args.temperature,
        "top_p": args.top_p,
        "presence_penalty": args.presence_penalty,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "results": results,
    }
    write_json(Path(args.out), payload)
    print(f"Saved LiveCodeBench v6 results to {args.out}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BenchmarkError as err:
        print(f"error: {err}", file=sys.stderr)
        raise SystemExit(1)
