"""Official Aider Polyglot multilingual SEARCH/REPLACE + 2-turn repair benchmark runner."""

from __future__ import annotations

import argparse
import json
import re
import shutil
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

DEFAULT_POLYGLOT_DIR = Path("/tmp/polyglot-benchmark")
DEFAULT_MAX_TOKENS = 8192

# Deterministic 24-task stratified slice (8 Python + 8 Go + 8 Rust, all zero external deps)
SELECTED_TASKS: dict[str, list[str]] = {
    "python": [
        "affine-cipher",
        "book-store",
        "bowling",
        "dominoes",
        "forth",
        "poker",
        "react",
        "zebra-puzzle",
    ],
    "go": [
        "alphametics",
        "book-store",
        "bowling",
        "dominoes",
        "forth",
        "poker",
        "react",
        "zebra-puzzle",
    ],
    "rust": [
        "alphametics",
        "book-store",
        "bowling",
        "doubly-linked-list",
        "forth",
        "poker",
        "react",
        "xorcism",
    ],
}

SEARCH_REPLACE_RE = re.compile(
    r"([^\n`]+?)\n```[^\n]*\n<<<<<<< SEARCH\n(.*?)\n=======\n(.*?)\n>>>>>>> REPLACE\n```",
    re.DOTALL,
)
WHOLE_FILE_RE = re.compile(r"```(?:python|py|go|rust|rs)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def read_instructions(ex_dir: Path) -> str:
    parts: list[str] = []
    for name in ("instructions.md", "instructions.append.md"):
        p = ex_dir / ".docs" / name
        if p.is_file():
            parts.append(p.read_text(encoding="utf-8").strip())
    return "\n\n".join(parts)


def get_solution_and_test_files(ex_dir: Path, lang: str) -> tuple[list[str], list[str]]:
    cfg = json.loads((ex_dir / ".meta" / "config.json").read_text(encoding="utf-8"))
    sols = [f for f in cfg["files"]["solution"] if not f.endswith("Cargo.toml")]
    tests = list(cfg["files"]["test"])
    if lang == "go":
        tests = [f for f in tests if (ex_dir / f).is_file()]
    return sols, tests


def run_tests(work_dir: Path, lang: str) -> tuple[bool, str]:
    if lang == "python":
        cmd = [sys.executable, "-m", "pytest", "-q", "--tb=short"]
    elif lang == "go":
        cmd = ["go", "test", "./..."]
    elif lang == "rust":
        cmd = ["cargo", "test", "--", "--include-ignored"]
    else:
        raise ValueError(f"Unsupported language: {lang}")

    try:
        proc = subprocess.run(
            cmd,
            cwd=work_dir,
            text=True,
            capture_output=True,
            timeout=60,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "Test execution timed out after 60s."
    combined = (proc.stdout + "\n" + proc.stderr).strip()
    return proc.returncode == 0, combined[-3000:]


def apply_edits(work_dir: Path, sol_files: list[str], response: str) -> tuple[int, int]:
    """Apply Aider SEARCH/REPLACE blocks (or fallback to full-file block if single file). Returns (applied, failed)."""
    blocks = SEARCH_REPLACE_RE.findall(response or "")
    applied = 0
    failed = 0
    if blocks:
        for raw_path, search_txt, replace_txt in blocks:
            rel = raw_path.strip().strip("`*# ").lstrip("./")
            target = work_dir / rel
            if not target.is_file() and len(sol_files) == 1:
                target = work_dir / sol_files[0]
            if not target.is_file():
                failed += 1
                continue
            current = target.read_text(encoding="utf-8")
            if search_txt in current:
                target.write_text(current.replace(search_txt, replace_txt, 1), encoding="utf-8")
                applied += 1
            elif search_txt.strip() == "":
                target.write_text(replace_txt, encoding="utf-8")
                applied += 1
            else:
                failed += 1
        return applied, failed

    # Fallback: single whole-file fenced code block when model ignored SEARCH/REPLACE
    if len(sol_files) == 1:
        fences = WHOLE_FILE_RE.findall(response or "")
        if fences:
            (work_dir / sol_files[0]).write_text(fences[-1].strip() + "\n", encoding="utf-8")
            return 1, 1  # count 1 format miss so we still track edit-format compliance
    return 0, 1


def build_initial_prompt(lang: str, instructions: str, work_dir: Path, sol_files: list[str], test_files: list[str]) -> str:
    file_sections: list[str] = []
    for rel in sol_files:
        txt = (work_dir / rel).read_text(encoding="utf-8")
        file_sections.append(f"### Editable file: `{rel}`\n```{lang}\n{txt}\n```")
    for rel in test_files[:1]:
        txt = (work_dir / rel).read_text(encoding="utf-8")
        # Include test signatures / first 120 lines so exact exported API is unambiguous (same as Exercism/Aider)
        snippet = "\n".join(txt.splitlines()[:120])
        file_sections.append(f"### Reference test file (read-only): `{rel}`\n```{lang}\n{snippet}\n```")

    return (
        f"You are solving an Exercism {lang} coding task.\n"
        "Edit ONLY the editable solution file(s) using exact SEARCH/REPLACE blocks in this format:\n\n"
        f"{sol_files[0]}\n"
        f"```{lang}\n"
        "<<<<<<< SEARCH\n"
        "<exact existing lines>\n"
        "=======\n"
        "<new lines>\n"
        ">>>>>>> REPLACE\n"
        "```\n\n"
        "### Instructions\n"
        f"{instructions}\n\n"
        + "\n\n".join(file_sections)
    )


def verify_reference_harness(polyglot_dir: Path) -> None:
    """Verify our local pytest/go/cargo harness passes official reference solutions."""
    checks = [
        ("python", "affine-cipher", ".meta/example.py", "affine_cipher.py"),
        ("go", "alphametics", ".meta/example.go", "alphametics.go"),
        ("rust", "bowling", ".meta/example.rs", "src/lib.rs"),
    ]
    for lang, name, ex_rel, dst_rel in checks:
        src = polyglot_dir / lang / "exercises" / "practice" / name
        with tempfile.TemporaryDirectory(prefix=f"poly_ref_{lang}_") as td:
            wd = Path(td) / name
            shutil.copytree(src, wd)
            shutil.copyfile(wd / ex_rel, wd / dst_rel)
            ok, out = run_tests(wd, lang)
            if not ok:
                raise BenchmarkError(f"Reference harness failed on {lang}/{name}:\n{out}")
            print(f"[verify] {lang}/{name} reference solution: PASS", flush=True)


def run_model(
    base_url: str,
    model_id: str,
    polyglot_dir: Path,
    langs: list[str],
    *,
    per_lang: int = 8,
    seed: int = DEFAULT_SEED,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = 0.0,
    top_p: float | None = None,
    presence_penalty: float | None = None,
) -> dict[str, Any]:
    task_list = [(lang, name) for lang in langs for name in SELECTED_TASKS[lang][:per_lang]]
    print(f"\n=== [aider-polyglot] {model_id} ({len(task_list)} exercises) ===", flush=True)
    unload_all(base_url)
    load_s = load_model(base_url, model_id)
    if load_s > 0:
        print(f"Loaded in {load_s:.1f}s", flush=True)

    items: list[dict[str, Any]] = []
    by_lang: dict[str, dict[str, int]] = {l: {"pass1": 0, "pass2": 0, "total": 0} for l in langs}
    format_misses = 0
    total_wall = 0.0
    tps_samples: list[float] = []

    for idx, (lang, name) in enumerate(task_list, 1):
        src = polyglot_dir / lang / "exercises" / "practice" / name
        with tempfile.TemporaryDirectory(prefix=f"poly_{lang}_{name}_") as td:
            wd = Path(td) / name
            shutil.copytree(src, wd)
            sol_files, test_files = get_solution_and_test_files(wd, lang)
            instructions = read_instructions(wd)
            prompt1 = build_initial_prompt(lang, instructions, wd, sol_files, test_files)
            messages: list[dict[str, str]] = [{"role": "user", "content": prompt1}]

            pass1 = False
            pass2 = False
            task_wall = 0.0
            task_tok = 0
            task_tps: list[float] = []
            task_fmt_fail = 0
            last_err = ""

            for turn in (1, 2):
                req_body: dict[str, Any] = {
                    "model": model_id,
                    "messages": messages,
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
                dt = time.monotonic() - t0
                task_wall += dt
                choice = (resp.get("choices") or [{}])[0]
                content = str((choice.get("message") or {}).get("content") or "")
                timings = resp.get("timings") or {}
                usage = resp.get("usage") or {}
                pred_n = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
                tps = float(timings.get("predicted_per_second") or (pred_n / dt if dt > 0 and pred_n else 0.0))
                task_tok += pred_n
                if tps > 0:
                    task_tps.append(tps)
                    tps_samples.append(tps)

                applied, failed = apply_edits(wd, sol_files, content)
                if failed > 0:
                    task_fmt_fail += failed
                ok, test_out = run_tests(wd, lang)
                if ok:
                    if turn == 1:
                        pass1 = True
                    pass2 = True
                    break

                last_err = test_out
                if turn == 1:
                    messages.append({"role": "assistant", "content": content})
                    cur_files = "\n\n".join(
                        f"Current `{rel}`:\n```{lang}\n{(wd / rel).read_text(encoding='utf-8')}\n```"
                        for rel in sol_files
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "The tests failed. Fix the solution using exact SEARCH/REPLACE blocks.\n\n"
                                f"### Test output\n```\n{test_out[-2000:]}\n```\n\n{cur_files}"
                            ),
                        }
                    )

            by_lang[lang]["total"] += 1
            if pass1:
                by_lang[lang]["pass1"] += 1
            if pass2:
                by_lang[lang]["pass2"] += 1
            format_misses += task_fmt_fail
            total_wall += task_wall
            avg_t = round(sum(task_tps) / len(task_tps), 1) if task_tps else 0.0
            status = "PASS@1" if pass1 else ("PASS@2" if pass2 else "FAIL  ")
            print(
                f"  [{idx:02d}/{len(task_list)}] {lang:6s}/{name:20s} {status} | "
                f"{task_tok:4d} tok @ {avg_t:5.1f} t/s ({task_wall:4.1f}s) | fmt_miss={task_fmt_fail}",
                flush=True,
            )
            items.append(
                {
                    "lang": lang,
                    "exercise": name,
                    "pass1": pass1,
                    "pass2": pass2,
                    "format_misses": task_fmt_fail,
                    "completion_tokens": task_tok,
                    "decode_tps": avg_t,
                    "wall_s": round(task_wall, 2),
                    "last_error_tail": "" if pass2 else last_err[-300:],
                }
            )

    p1 = sum(1 for x in items if x["pass1"])
    p2 = sum(1 for x in items if x["pass2"])
    avg_tps = round(sum(tps_samples) / len(tps_samples), 1) if tps_samples else 0.0
    print(
        f"  => SUMMARY {model_id}: pass@1={p1}/{len(items)} ({100.0*p1/len(items):.1f}%) | "
        f"pass@2={p2}/{len(items)} ({100.0*p2/len(items):.1f}%) | fmt_misses={format_misses} | "
        f"avg {avg_tps} t/s | wall {total_wall:.1f}s",
        flush=True,
    )
    return {
        "model": model_id,
        "load_seconds": round(load_s, 1),
        "pass1": p1,
        "pass2": p2,
        "total": len(items),
        "pass1_pct": round(100.0 * p1 / len(items), 1) if items else 0.0,
        "pass2_pct": round(100.0 * p2 / len(items), 1) if items else 0.0,
        "format_misses": format_misses,
        "by_lang": by_lang,
        "avg_decode_tps": avg_tps,
        "total_wall_s": round(total_wall, 1),
        "exercises": items,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Aider Polyglot multilingual SEARCH/REPLACE coding benchmark.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--models", nargs="*", default=[])
    parser.add_argument("--polyglot-dir", default=str(DEFAULT_POLYGLOT_DIR))
    parser.add_argument("--langs", nargs="+", default=["python", "go", "rust"])
    parser.add_argument("--per-lang", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--presence-penalty", type=float, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--verify-harness", action="store_true")
    parser.add_argument("--hardware", default="")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    poly_dir = Path(args.polyglot_dir)
    if args.verify_harness:
        verify_reference_harness(poly_dir)
        if not args.models:
            return 0

    if not args.models or not args.out:
        parser.error("--models and --out are required unless only --verify-harness is used")

    base_url = normalize_url(args.base_url)
    results = [
        run_model(
            base_url,
            m,
            poly_dir,
            args.langs,
            per_lang=args.per_lang,
            seed=args.seed,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            presence_penalty=args.presence_penalty,
        )
        for m in args.models
    ]
    payload = {
        "suite": "aider-polyglot",
        "dataset": "Aider-AI/polyglot-benchmark",
        "hardware": args.hardware or detect_hardware_label(base_url),
        "temperature": args.temperature,
        "top_p": args.top_p,
        "presence_penalty": args.presence_penalty,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "results": results,
    }
    write_json(Path(args.out), payload)
    print(f"Saved Aider Polyglot results to {args.out}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BenchmarkError as err:
        print(f"error: {err}", file=sys.stderr)
        raise SystemExit(1)
