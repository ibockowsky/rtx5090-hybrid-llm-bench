# `llama-hybrid-bench` — Hybrid GPU+RAM Local LLM Benchmark Template

A zero-dependency (Python 3.10+ stdlib), model-agnostic **GitHub Template Repository** for tuning and benchmarking local LLMs running on **`llama.cpp`** in **hybrid GPU VRAM + System RAM** setups (dynamic MoE expert caching, lazy embedding offload, speculative decoding, and long-context KV quantization).

Designed for both **humans and autonomous coding agents** — read [`AGENTS.md`](AGENTS.md) for the machine-executable benchmark protocol and [`PLAYBOOK.md`](PLAYBOOK.md) for GPU+RAM tuning formulas.

## Included Benchmark Suites

| Suite | Module | What It Measures | Automated Checks |
|---|---|---|---:|
| **Speed & VRAM** | [`benchmarks/speed.py`](benchmarks/speed.py) | Cold vs warm MoE-cache decode `t/s`, speculative draft acceptance %, 5.5K prefill, live `nvidia-smi` VRAM | Throughput + VRAM |
| **Isolated Coding** | [`benchmarks/coding.py`](benchmarks/coding.py) | Fresh unload/reload Python coding (`intervals`, AST-verified `expr_eval`, `async_pool`) | **32 unit tests** |
| **Thinking ON vs OFF** | [`benchmarks/coding.py`](benchmarks/coding.py) (`--thinking both`) | Speed vs accuracy trade-off toggling `enable_thinking` per request | **32 × 2 modes** |
| **Long Context (`8K→110K+`)** | [`benchmarks/context.py`](benchmarks/context.py) | Prefill/TTFT/decode scaling + 3-depth codebase needle retrieval (early, middle bug, late) | **12 needles** |
| **Agentic Tool-Calling** | [`benchmarks/agentic.py`](benchmarks/agentic.py) | Native OpenAI Jinja tools: parallel typed calls, multi-turn `edit_file` + `unittest` patch loop, SQL error recovery, strict enum boundaries | **12 checks** |
| **Developer Vision** | [`benchmarks/vision.py`](benchmarks/vision.py) | 4 deterministic `920×520` PNG fixtures (`fixtures/vision/`): terminal traceback OCR, chart arithmetic, unlabelled UI layout defects, directed topology tracing | **16 checks** |
| **Terminal-Bench 2.0** | [`benchmarks/terminal_bench.py`](benchmarks/terminal_bench.py) | Official [`harbor`](https://github.com/harbor-framework/harbor) + `terminus-2` Docker agent runner & JSON exporter | **10–89 Docker tasks** |

## Quick Start

1. Click **"Use this template"** on GitHub (or clone this repo).
2. Configure your `llama.cpp` router presets based on [`presets/models.hybrid.ini.example`](presets/models.hybrid.ini.example) and launch:
   ```bash
   llama serve --host 127.0.0.1 --port 9931 --models-max 1 --models-preset presets/models.hybrid.ini
   ```
3. Run any combination of suites and auto-generate `REPORT.md` + dark SVG charts:
   ```bash
   python3 run_suite.py \
     --base-url http://127.0.0.1:9931 \
     --models model-1 model-2 \
     --suites speed coding context agentic vision \
     --vram-cmd "nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits" \
     --hardware "RTX 5090 32 GB · 64 GB DDR5-6000 · llama.cpp"
   ```

## Repository Layout

```text
├── AGENTS.md                        # Operating instructions for autonomous coding agents
├── PLAYBOOK.md                      # Hybrid GPU+RAM tuning guide (16/24/32 GB VRAM tiers)
├── run_suite.py                     # Unified CLI runner for all suites + auto report
├── render_report.py                 # Multi-model SVG chart & REPORT.md leaderboard generator
├── benchmarks/
│   ├── common.py                    # Shared router lifecycle, HTTP, VRAM, and parsers
│   ├── speed.py                     # Cold/warm decode, MTP acceptance, prefill, VRAM
│   ├── coding.py                    # 32-test isolated coding + Thinking ON/OFF toggle
│   ├── context.py                   # 8K -> 110K+ long-context scaling & needle retrieval
│   ├── agentic.py                   # 4-flow OpenAI Jinja tool-calling & unittest loop
│   ├── vision.py                    # 4-screenshot multimodal developer grounding suite
│   └── terminal_bench.py            # Harbor + terminus-2 Terminal-Bench 2.0 wrapper/exporter
├── fixtures/vision/                 # 4 deterministic 920x520 developer PNG fixtures
├── scripts/generate_vision_fixtures.py
├── presets/models.hybrid.ini.example
├── results/                         # Normalized JSON outputs (populated on run)
└── charts/                          # Generated SVG charts (populated on run)
```

## Reference Implementation

See [`ibockowsky/qwen4-llama-bench`](https://github.com/ibockowsky/qwen4-llama-bench) for a complete published benchmark campaign created with this methodology on an RTX 5090 (32 GB) + Ryzen 9 9950X3D + 64 GB DDR5-6000.

## License

MIT
