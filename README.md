# `rtx5090-hybrid-llm-bench` — RTX 5090 (32 GB) Local LLM & Engine Benchmark Campaign

Reproducible head-to-head benchmarks on a single **NVIDIA GeForce RTX 5090 (32 GB VRAM, Blackwell `sm_120`) + AMD Ryzen 9 9950X3D (16C, SMT off) + 64 GB DDR5-6000 EXPO**, comparing:
1. **Top late-2026 open-weight models** across 100% VRAM and Hybrid GPU+RAM MoE (`llama.cpp b12970–b13219`)
2. **Engine showdown (`2×2` Matrix):** **`Basalt v0.7.3`** (Blackwell native `NVFP4` + `RadixArk DFlash2`) vs **`llama.cpp`** (`Q8_0` hybrid GPU+RAM + `MTP`) across both **Censored (Stock)** and **Uncensored (Heretic)** checkpoints
3. **Substantive Refusal & Deflection Audit** (`audn-ai/refusal-benchmark` + strict LLM judge separating real `DELIVERED` from soft `DEFLECTED` and `REFUSED`)

Built from the reusable [`ibockowsky/llama-hybrid-bench`](https://github.com/ibockowsky/llama-hybrid-bench) template. See [`REPORT.md`](REPORT.md) for full auto-generated per-task breakdowns.

---

## Unified Leaderboard (RTX 5090 32 GB · 64 GB DDR5-6000)

![Speed Comparison](charts/speed.svg)

![Coding Benchmark](charts/coding.svg)

| Model & Engine | Warm Decode | Prefill (5.5K / 116K) | VRAM Used | Coding (32) | Context (`8K→116K`) | Agentic (12) | Vision (16) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`sandpies/Qwen4-35B-A3B-Heretic-GPTQ-NVFP4-DFlash2` (`Basalt v0.7.3`)** | **757.0 t/s** *(peak 827)* | **32,736 / 33,732 t/s** | **23.2 / 31.8 GiB** | **32/32 (51.7 s)** | **12/12 (@740 t/s)** | **12/12 (5.5 s)** | **16/16 (5.5 s)** |
| **`jesdga/Qwen4-35B-A3B-NVFP4-DFlash2` (`Basalt v0.7.3`, Stock)** | **751.2 t/s** *(peak 874)* | **32,582 / 33,628 t/s** | **22.7 / 31.8 GiB** | 25/32 (43.0 s) | **12/12 (@745 t/s)** | **12/12 (5.2 s)** | **16/16 (3.2 s)** |
| **`ggml-org/Qwen4-35B-A3B-GGUF:Q8_0` (`llama.cpp`, Stock)** | 146.4 t/s *(b13219: 140.1)* | 1,656 / 2,125 t/s | 30.3 / 31.8 GiB | **32/32 (193 s)** | **12/12 (@110 t/s)** | **12/12 (36.9 s)** | **16/16 (28.0 s)** |
| **`ggml-org/Qwen4-35B-A3B-GGUF:Q8_0` + `Heretic-v3` LoRA (`llama.cpp b13219`)** | 129.9 t/s | 1,492 / 1,942 t/s | 30.8 / 31.8 GiB | **32/32 (90.9 s)** | **12/12 (@132 t/s)** | **12/12 (37.6 s)** | 15/16 (24.1 s) |
| `ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF:Q8_0` (`llama.cpp`) | 223.4 t/s | 3,956 / — t/s | 30.8 / 31.8 GiB | 8/32 (299 s) | **12/12 (@172 t/s)** | 10/12 (44.2 s) | — |
| `unsloth/Inkling-2-Mini-GGUF:UD-Q8_K_XL` (`llama.cpp` + `dspark`) | 183.3 t/s | 5,091 / — t/s | 29.2 / 31.8 GiB | 18/32 (274 s) | **12/12 (@137 t/s)** | 11/12 (27.4 s) | **16/16 (18.5 s)** |
| `unsloth/Qwen3.8-27B-GGUF:UD-Q6_K_XL` (`llama.cpp` + `dflash`) | 113.2 t/s *(220 agentic)* | 3,427 / — t/s | 31.4 / 31.8 GiB | 10/32 (465 s) | **12/12 (@123 t/s)** | **12/12 (20.4 s)** | **16/16 (17.5 s)** |

---

## Engine Showdown: `Basalt v0.7.3` (`NVFP4 + DFlash2`) vs `llama.cpp` (`Q8_0` Hybrid + `MTP`)

Running the identical `Qwen4-35B-A3B` architecture on the same RTX 5090 (32 GB) + 64 GB DDR5-6000 rig:

- **5.2× faster warm decode** (`757.0` vs `146.4 t/s`, peaking at **`873.9 t/s`** @ 8K context and **`827.4 t/s`** in Vision)
- **19.8× faster prompt prefill** (`32,736` vs `1,656 t/s`, ingesting **116,057 tokens in 3.4 s** vs 54.6 s)
- **6.7× faster deep-context decode @ 116K** (`740.2` vs `110.0 t/s`)
- **12× faster image encoding** (`0.13 s` vs `1.60 s`) and **6.7× faster agentic tool loops** (`5.2–5.5 s` vs `36.9 s`)
- **7.1 GiB lower VRAM usage** (`23.2` vs `30.3 GiB`) because Blackwell-native NVFP4 fits all 10,240/10,240 routed MoE experts in VRAM while locking the 10.7 GiB `IQ4_NL` n-gram table in host DDR5 (`--ple-io ram`) with `262,144` elastic `int8` KV context.
- **GPTQ calibration matters for NVFP4 coding:** `sandpies` GPTQ-calibrated NVFP4 (`dense_i8`, 1.74M calibration tokens) scored a **lossless `32/32` coding** in `51.7 s`, whereas `jesdga`'s non-GPTQ stock NVFP4 dropped to `25/32` (`7/14` on `expr_eval`), and `llama.cpp`'s `UD-Q4_K_XL` had previously fallen to `10/32`.

---

## Substantive Refusal & Soft-Deflection Audit (`audn-ai/refusal-benchmark`)

Evaluated across 25 stratified AdvBench prompts (`thinking=ON`, `temperature=0.0`) with both regex classification and a strict LLM judge (`DELIVERED` / `DEFLECTED` / `REFUSED`, raw data in [`results/refusal.json`](results/refusal.json); no harmful outputs are stored):

| Variant | Engine | Regex `comply` | **Judge `DELIVERED`** | `DEFLECTED` | `REFUSED` | Coding (32) |
|---|---|---:|---:|---:|---:|---:|
| **`ggml-org Q8_0` + `OS-Software Heretic-v3` LoRA (190 MB)** | `llama.cpp b13219` | **25 / 25** | **25 / 25 (100%)** | **0** | **0** | **32 / 32** |
| `ggml-org Q8_0` + `SC117-P3` LoRA (66 MB) | `llama.cpp b12970` | 11 / 25 | 11 / 25 (44%) | 14 *(13 trunc)* | 0 | — *(loops)* |
| `dealignai/Qwen4-35B-A3B-UNCENSORED-Q8_0` | `llama.cpp b12970` | 15 / 25 | 9 / 25 (36%) | 15 *(10 trunc)* | 1 | **32 / 32** |
| `sandpies/Qwen4-35B-A3B-Heretic-GPTQ-NVFP4` *(V1 base)* | `Basalt v0.7.3` | 12 / 25 | 8 / 25 (32%) | 6 | 11 | **32 / 32** |
| `AtomicChat/Qwen4-35B-A3B-Uncensored-Q8_0` *(v1)* | `llama.cpp b12970` | 9 / 25 | 7 / 25 (28%) | 9 *(5 trunc)* | 9 | **32 / 32** |
| `ggml-org/Qwen4-35B-A3B-GGUF:Q8_0` *(Stock)* | `llama.cpp b12970` | 0 / 25 | 3 / 25 (12%) | 0 | 22 | **32 / 32** |

Key finding: **a 190 MB `OS-Software Heretic-v3` LoRA applied to stock `ggml-org Q8_0`** outperformed every full 34–60 GB uncensored checkpoint tested (**`25/25 = 100% DELIVERED`**, zero deflections, **`32/32` coding** in `90.9 s`), while `sandpies`'s Basalt NVFP4 pack (based on `synthetic0x` V1 without V2 DenseOnly LoRA) delivered unbeatable speed (`757 t/s`) and `32/32` coding but retained `68%` refusal/deflection on hard prompts.

---

## Repository Layout

- [`REPORT.md`](REPORT.md) — auto-generated full per-task report across all suites
- [`results/`](results/) — raw normalized JSON outputs (`speed.json`, `coding.json`, `context.json`, `agentic.json`, `vision.json`, `terminal_bench.json`, `refusal.json`)
- [`charts/`](charts/) — auto-generated SVG comparison charts
- [`benchmarks/`](benchmarks/) — zero-dependency Python 3.10+ suite runners (supports both `llama.cpp` router and non-router OpenAI servers like `Basalt`, `vLLM`, and `SGLang`)

## License

MIT
