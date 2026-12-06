# Agent Operating Guide (`llama-hybrid-bench`)

This repository is a reusable benchmark template designed so any coding agent (Claude Code, Pi, Codex, Antigravity, or custom harnesses) can reproducibly tune and benchmark **local LLMs running in hybrid GPU + System RAM configurations** via `llama.cpp`.

## 1. Pre-Flight Hardware & Router Checklist

Before running any benchmark suite:
1. **Detect hardware limits:**
   - GPU total/free VRAM (`nvidia-smi --query-gpu=name,memory.used,memory.free,memory.total --format=csv,noheader`)
   - System RAM capacity and speed (DDR4/DDR5 MT/s — verify XMP/EXPO is enabled, as cold MoE streaming is RAM-bandwidth bound)
   - CPU physical core count (for `-t` thread tuning on CPU-computed MoE misses)
   - `llama.cpp` build version (`GET /props` on the router)
2. **Enforce single-model VRAM safety:**
   - Always launch `llama serve` with **`--models-max 1`** when models occupy >50% of GPU VRAM so concurrent requests never double-load two models into VRAM.
3. **Never spill into Shared GPU Memory (Windows WDDM / Linux unified fallback):**
   - Measure live VRAM immediately after a warm generation using `--vram-cmd`.
   - Leave **>= 1.2–1.6 GB** VRAM headroom on desktop GUI machines (`>= 0.5 GB` headless).
   - If decode speed drops suddenly by >50% when raising `--moe-cache-mib` or `ubatch-size`, you have spilled into host memory — step down by `1024 MiB`.

## 2. Hybrid GPU+RAM Tuning Protocol (Per Model)

For every new model added to a benchmark run, apply this order:

1. **Determine placement mode:**
   - **Fits 100% in VRAM** (`GGUF_GB + KV_cache_GB + mmproj_GB + draft_GB + 1.5 GB <= VRAM_GB`): use `-ngl 99` with no `--cpu-moe`.
   - **Hybrid GPU+RAM Sparse MoE** (`GGUF_GB > VRAM_GB` and fits in `VRAM + RAM`): use **`--cpu-moe`** + dynamic GPU LRU expert cache **`--moe-cache-mib`** instead of static `-ncmoe` splits (typically 2–2.5× faster once warm).
   - **Models with large n-gram / per-layer embeddings** (e.g., Qwen4): add **`--lazy-mode on -ot per_layer_token_embd=CPU`**.
2. **Tune the 4 high-leverage knobs (measure, never guess):**
   - **`--moe-cache-mib`:** sweep up to `~VRAM - KV_cache - non_MoE_weights - 1.5 GB`.
   - **`--moe-cache-cpu-share`:** sweep `0.0, 0.25, 0.50, 0.75, 0.95` (or run `llama.cpp`'s `scripts/moe-cache-tune.py`) to balance PCIe upload vs CPU RAM compute for cache misses.
   - **Speculative draft (`MTP` / `dspark` / `eagle3`):** sweep `--spec-draft-n-max` (`0 / 1 / 2 / 3 / 4`). Expect an inverted-U curve; stop at the empirical peak (often `n-max = 2`).
   - **Batching:** start with `batch-size = 8192`, `ubatch-size = 2048`. Avoid oversized `ubatch-size = 4096` unless verified not to regress decode or spill VRAM.

## 3. Running Benchmarks

All Python scripts require **Python 3.10+ stdlib only** (no `pip install`).

```bash
# Full standard battery across one or more models on the router
python3 run_suite.py \
  --base-url http://127.0.0.1:9931 \
  --models model-a model-b \
  --suites speed coding context agentic vision \
  --vram-cmd "nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits" \
  --hardware "GPU · CPU · RAM · llama.cpp <build>"

# Optional: Thinking ON vs OFF comparison on 32 coding tests
python3 run_suite.py \
  --base-url http://127.0.0.1:9931 \
  --models model-a \
  --suites thinking

# Optional: Official Terminal-Bench 2.0 pilot (requires Docker + `uv tool install harbor`)
python3 -m benchmarks.terminal_bench \
  --base-url http://127.0.0.1:9931 \
  --model model-a \
  --dataset terminal-bench-sample@2.0 \
  --out results/terminal_bench.json

# Regenerate SVG charts + REPORT.md leaderboard
python3 render_report.py
```

## 4. Publishing & Hygiene Rules

Before committing or pushing results to a public repository:
- Use **canonical Hugging Face model IDs** in `results/*.json` (e.g., `org/Model-GGUF:Q8_0`), not local aliases.
- **Never commit** private IPs (Tailscale/LAN), SSH hostnames, local home directory paths, API keys, or tokens.
- Keep `results/harbor-jobs/` out of git (already gitignored); commit only normalized `results/*.json`, `charts/*.svg`, and `REPORT.md`.
- Always verify every script with `python3 -m py_compile` before committing.
