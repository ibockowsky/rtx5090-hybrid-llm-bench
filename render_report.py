#!/usr/bin/env python3
"""Model-agnostic SVG chart and Markdown leaderboard generator (stdlib only)."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

PALETTE = ["#22c55e", "#38bdf8", "#a78bfa", "#f59e0b", "#f43f5e", "#14b8a6", "#e879f9"]


def short_label(model_id: str, max_len: int = 34) -> str:
    clean = model_id.split("/")[-1].replace("-GGUF", "")
    return clean if len(clean) <= max_len else clean[: max_len - 1] + "…"


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def render_speed_svg(data: dict[str, Any], out_path: Path) -> None:
    rows = data.get("results", [])
    if not rows:
        return
    subtitle = data.get("hardware", "Hybrid GPU+RAM llama.cpp benchmark")
    width = 880
    pad = 24
    panel_gap = 20
    panel_w = (width - pad * 2 - panel_gap) // 2
    header_h = 62
    row_h = 66
    panel_h = header_h + len(rows) * row_h + 18
    height = pad * 2 + panel_h + 36

    max_decode = max((float(r.get("decode_warm_tps", 0)) for r in rows), default=1.0) or 1.0
    max_prefill = max((float(r.get("prefill_tps", 0)) for r in rows), default=1.0) or 1.0

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "  .bg { fill: #0d1117; }",
        "  .card { fill: #161b22; stroke: #30363d; stroke-width: 1; }",
        "  .track { fill: #21262d; }",
        "  .title { fill: #f0f6fc; font: 600 15px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "  .sub { fill: #8b949e; font: 400 11.5px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "  .lbl { fill: #e6edf3; font: 600 12px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .val { fill: #f0f6fc; font: 700 12.5px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .note { fill: #8b949e; font: 400 10.5px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .foot { fill: #8b949e; font: 400 11px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "</style>",
        f'<rect class="bg" width="{width}" height="{height}" rx="12" />',
    ]

    panels = [
        ("Decode Speed (Warm Cache)", "512-token code generation", "decode_warm_tps", max_decode, True),
        ("Prompt Prefill Speed", "5.5K-token TypeScript prompt", "prefill_tps", max_prefill, False),
    ]
    for p_idx, (title, p_sub, field, max_val, is_decode) in enumerate(panels):
        px = pad + p_idx * (panel_w + panel_gap)
        py = pad
        parts.append(f'<rect class="card" x="{px}" y="{py}" width="{panel_w}" height="{panel_h}" rx="10" />')
        parts.append(f'<text class="title" x="{px + 18}" y="{py + 28}">{html.escape(title)}</text>')
        parts.append(f'<text class="sub" x="{px + 18}" y="{py + 46}">{html.escape(p_sub)}</text>')
        bar_x = px + 18
        bar_w = panel_w - 36
        for idx, row in enumerate(rows):
            ry = py + header_h + idx * row_h
            val = float(row.get(field, 0.0))
            fw = max(8.0, (val / max_val) * bar_w)
            color = PALETTE[idx % len(PALETTE)]
            lbl = short_label(str(row.get("model", "")), 26)
            val_txt = f"{val:,.1f} t/s" if is_decode else f"{val:,.0f} t/s"
            if is_decode:
                vram = row.get("vram_used_mib")
                vtot = row.get("vram_total_mib")
                v_str = f" · VRAM {vram/1024:.1f}/{vtot/1024:.1f} GiB" if (vram and vtot) else ""
                note = f"cold {row.get('decode_cold_tps', 0):.1f} t/s · load {row.get('load_seconds', 0):.1f}s{v_str}"
            else:
                ptok = int(row.get("prefill_tokens", 5500) or 5500)
                secs = (ptok / val) if val > 0 else 0.0
                note = f"~{secs:.2f}s ({ptok:,} tok) · draft {row.get('mtp_acceptance_pct', 0):.1f}%"
            parts.append(f'<text class="lbl" x="{bar_x}" y="{ry + 14}">{html.escape(lbl)}</text>')
            parts.append(f'<text class="val" x="{bar_x + bar_w}" y="{ry + 14}" text-anchor="end">{html.escape(val_txt)}</text>')
            parts.append(f'<rect class="track" x="{bar_x}" y="{ry + 22}" width="{bar_w}" height="10" rx="5" />')
            parts.append(f'<rect fill="{color}" x="{bar_x}" y="{ry + 22}" width="{fw:.1f}" height="10" rx="5" />')
            parts.append(f'<text class="note" x="{bar_x}" y="{ry + 48}">{html.escape(note)}</text>')

    parts.append(f'<text class="foot" x="{pad}" y="{height - 14}">{html.escape(subtitle)}</text>')
    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def render_coding_svg(data: dict[str, Any], out_path: Path) -> None:
    rows = data.get("results", [])
    if not rows:
        return
    rows = sorted(rows, key=lambda r: (-int(r.get("total_passed", 0)), float(r.get("total_wall_s", 0))))
    subtitle = data.get("hardware", "Hybrid GPU+RAM llama.cpp benchmark")
    width = 880
    pad = 24
    header_h = 64
    row_h = 74
    card_h = header_h + len(rows) * row_h + 18
    height = pad * 2 + card_h + 32

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "  .bg { fill: #0d1117; }",
        "  .card { fill: #161b22; stroke: #30363d; stroke-width: 1; }",
        "  .track { fill: #21262d; }",
        "  .title { fill: #f0f6fc; font: 600 15px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "  .sub { fill: #8b949e; font: 400 11.5px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "  .lbl { fill: #e6edf3; font: 600 12.5px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .val { fill: #f0f6fc; font: 700 12.5px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .note { fill: #8b949e; font: 400 11px ui-monospace, SFMono-Regular, Menlo, monospace; }",
        "  .foot { fill: #8b949e; font: 400 11px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }",
        "</style>",
        f'<rect class="bg" width="{width}" height="{height}" rx="12" />',
        f'<rect class="card" x="{pad}" y="{pad}" width="{width - pad * 2}" height="{card_h}" rx="10" />',
        f'<text class="title" x="{pad + 20}" y="{pad + 30}">Isolated Coding Benchmark (32 Executable Unit Tests)</text>',
        f'<text class="sub" x="{pad + 20}" y="{pad + 48}">intervals (10) · AST-verified expr_eval (14) · async_pool (8) · cache_prompt=false</text>',
    ]
    bar_x = pad + 20
    bar_w = width - pad * 2 - 40
    for idx, row in enumerate(rows):
        ry = pad + header_h + idx * row_h
        passed = int(row.get("total_passed", 0))
        total = max(1, int(row.get("total_tests", 32)))
        pct = passed / total * 100.0
        fw = max(8.0, (passed / total) * bar_w)
        color = "#22c55e" if passed == total else ("#38bdf8" if pct >= 80 else "#f59e0b")
        think = row.get("enable_thinking")
        suffix = "" if think is None else (" [think=ON]" if think else " [think=OFF]")
        lbl = short_label(str(row.get("model", "")), 38) + suffix
        tasks = row.get("tasks", {})
        note = (
            f"intervals {tasks.get('intervals', {}).get('passed', 0)}/10 · "
            f"expr_eval {tasks.get('expr_eval', {}).get('passed', 0)}/14 · "
            f"async_pool {tasks.get('async_pool', {}).get('passed', 0)}/8 · "
            f"{row.get('total_tokens', 0):,} tok · {row.get('total_wall_s', 0):.1f}s @ {row.get('avg_decode_tps', 0):.1f} t/s"
        )
        parts.append(f'<text class="lbl" x="{bar_x}" y="{ry + 16}">{html.escape(lbl)}</text>')
        parts.append(f'<text class="val" x="{bar_x + bar_w}" y="{ry + 16}" text-anchor="end">{passed}/{total} ({pct:.1f}%)</text>')
        parts.append(f'<rect class="track" x="{bar_x}" y="{ry + 24}" width="{bar_w}" height="11" rx="5.5" />')
        parts.append(f'<rect fill="{color}" x="{bar_x}" y="{ry + 24}" width="{fw:.1f}" height="11" rx="5.5" />')
        parts.append(f'<text class="note" x="{bar_x}" y="{ry + 52}">{html.escape(note)}</text>')

    parts.append(f'<text class="foot" x="{pad}" y="{height - 14}">{html.escape(subtitle)}</text>')
    parts.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def render_markdown_report(results_dir: Path, charts_dir: Path, report_out: Path) -> None:
    speed_d = _load_json(results_dir / "speed.json")
    coding_d = _load_json(results_dir / "coding.json")
    thinking_d = _load_json(results_dir / "thinking.json")
    context_d = _load_json(results_dir / "context.json")
    agentic_d = _load_json(results_dir / "agentic.json")
    vision_d = _load_json(results_dir / "vision.json")
    tb_d = _load_json(results_dir / "terminal_bench.json")

    hw = next(
        (d.get("hardware") for d in (speed_d, coding_d, context_d, agentic_d, vision_d, tb_d) if d and d.get("hardware")),
        "Local llama.cpp Hybrid GPU+RAM Setup",
    )

    lines = [
        "# Hybrid GPU+RAM Benchmark Report",
        "",
        f"**Hardware / Runtime:** {hw}",
        "",
    ]

    # Build unified multi-model leaderboard
    models: dict[str, dict[str, str]] = {}

    def ensure(m: str) -> dict[str, str]:
        return models.setdefault(m, {})

    if speed_d:
        for r in speed_d.get("results", []):
            row = ensure(r["model"])
            row["warm_tps"] = f"{r['decode_warm_tps']:.1f} t/s"
            row["prefill_tps"] = f"{r['prefill_tps']:,.0f} t/s"
            if r.get("vram_used_mib") and r.get("vram_total_mib"):
                row["vram"] = f"{r['vram_used_mib']/1024:.1f}/{r['vram_total_mib']/1024:.1f} GiB"
    if coding_d:
        for r in coding_d.get("results", []):
            row = ensure(r["model"])
            row["coding"] = f"{r['total_passed']}/{r['total_tests']} ({r['total_wall_s']:.0f}s)"
    if context_d:
        for r in context_d.get("results", []):
            row = ensure(r["model"])
            last = r["tiers"][-1] if r.get("tiers") else {}
            row["context"] = f"{r['total_needles_passed']}/{r['total_needles']} (@{last.get('decode_tps', 0):.0f} t/s)"
    if agentic_d:
        for r in agentic_d.get("results", []):
            row = ensure(r["model"])
            row["agentic"] = f"{r['total_passed']}/{r['total_checks']} ({r['total_schema_errors']} err)"
    if vision_d:
        for r in vision_d.get("results", []):
            row = ensure(r["model"])
            row["vision"] = f"{r['total_passed']}/{r['total_checks']}"
    if tb_d:
        row = ensure(tb_d["model"])
        row["tb2"] = f"{tb_d['passed']}/{tb_d['total']} ({tb_d['pass_rate_pct']:.0f}%)"

    if models:
        lines.extend(
            [
                "## Unified Leaderboard",
                "",
                "| Model | Warm Decode | Prefill (5.5K) | VRAM | Coding (32) | Context Needles | Agentic (12) | Vision (16) | Terminal-Bench |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for m, stats in models.items():
            lines.append(
                f"| `{m}` | {stats.get('warm_tps', '—')} | {stats.get('prefill_tps', '—')} | "
                f"{stats.get('vram', '—')} | {stats.get('coding', '—')} | {stats.get('context', '—')} | "
                f"{stats.get('agentic', '—')} | {stats.get('vision', '—')} | {stats.get('tb2', '—')} |"
            )
        lines.append("")

    if (charts_dir / "speed.svg").is_file():
        lines.extend(["## Speed & Prefill", "", f"![Speed comparison]({charts_dir.name}/speed.svg)", ""])
    if (charts_dir / "coding.svg").is_file():
        lines.extend(["## Isolated Coding (32 Unit Tests)", "", f"![Coding benchmark]({charts_dir.name}/coding.svg)", ""])
    if thinking_d and (charts_dir / "thinking.svg").is_file():
        lines.extend(["## Thinking ON vs OFF", "", f"![Thinking comparison]({charts_dir.name}/thinking.svg)", ""])

    report_out.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(f"Generated {report_out}")


def generate_all(results_dir: Path, charts_dir: Path, report_out: Path) -> None:
    if d := _load_json(results_dir / "speed.json"):
        render_speed_svg(d, charts_dir / "speed.svg")
        print(f"Generated {charts_dir / 'speed.svg'}")
    if d := _load_json(results_dir / "coding.json"):
        render_coding_svg(d, charts_dir / "coding.svg")
        print(f"Generated {charts_dir / 'coding.svg'}")
    if d := _load_json(results_dir / "thinking.json"):
        render_coding_svg(d, charts_dir / "thinking.svg")
        print(f"Generated {charts_dir / 'thinking.svg'}")
    render_markdown_report(results_dir, charts_dir, report_out)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate SVG charts and Markdown leaderboard from results JSON.")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--charts-dir", default="charts")
    parser.add_argument("--report-out", default="REPORT.md")
    args = parser.parse_args()
    generate_all(Path(args.results_dir), Path(args.charts_dir), Path(args.report_out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
