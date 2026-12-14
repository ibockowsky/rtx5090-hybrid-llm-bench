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
| **`sandpies/Qwen4-35B-A3B-Unbound-v1.2-MXFP8L4` (`Basalt v0.7.3`)** | **832.4 t/s** *(peak 1,169)* | **26,451 / 30,282 t/s** | **23.1 / 31.8 GiB** | **32/32 (19.5 s)** | **12/12 (@691 t/s)** | **12/12 (4.5 s)** | — |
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

## Custom `llama.cpp` Blackwell Turbo Build (6 Open Upstream PRs on `sm_120a`)

Custom native Windows `sm_120a` (CUDA 13.4, AVX-512) build on [`ibockowsky/llama.cpp@ibockowsky/blackwell-qwen4-turbo`](https://github.com/ibockowsky/llama.cpp/tree/ibockowsky/blackwell-qwen4-turbo) integrating 6 open upstream PRs on top of `upstream/master` (`06e5baa97`): `#33695` (Qwen4 DFlash2), `#33912` (Qwen4 FP8 KV cache), `#33537` (DFlash reserve buffer bloat fix, saving ~600 MiB VRAM), `#33976` (Qwen4 PLE/engram hot-row RAM cache), `#34173` (NVIDIA `MUL_MAT_ID` for MoE cache), and `#34310` (CUDA pipelined quantized MoE MMQ). Raw data: [`results/llama_turbo_6pr.json`](results/llama_turbo_6pr.json).

![llama.cpp Blackwell Turbo 6-PR Build](charts/llama_turbo_6pr.svg)

| Configuration (`Qwen4-35B-A3B Q8_0`, RTX 5090) | Warm Decode | 116K Prefill | 116K Decode | Coding (32) | Context (12) | Agentic (12) |
|---|---:|---:|---:|---:|---:|---:|
| `b13219` Stock `Q8_0` + MTP (`Q8 KV`, `20G` MoE) | 140.1 t/s | 2,125 t/s | ~140 t/s | **32/32** (193 s) | **12/12** | **12/12** (36.9 s) |
| `b13219` `Heretic-v3` `Q8_0` + MTP (`Q8 KV`, `20G` MoE) | 129.9 t/s | 1,942 t/s | 132.0 t/s | **32/32** (90.9 s) | **12/12** | **12/12** (37.6 s) |
| **Turbo 6-PR Stock `Q8_0` + DFlash2 (`FP8 KV`, `22G` MoE)** | **192.1 t/s** *(+37.1%)* | — | — | — | — | — |
| **Turbo 6-PR `Heretic-v3` + DFlash2 (`FP8 KV`, `22G` MoE)** | **178.0 t/s** *(+37.0%)* | **2,227 t/s** *(64K: 2,306)* | **161.2 t/s** *(32K: 172.2)* | 25/32 (144.7 s)* | **12/12** | — |
| **Turbo 6-PR `Heretic-v3` + DFlash2 (`Q8 KV`, `21G` MoE)** | **175.6 t/s** *(LCB peak **256.4**)* | **2,243 t/s** *(+15.5%)* | **155.0 t/s** *(+17.4%)* | **32/32 (86.4 s)** | **12/12** | **12/12 (33.4 s)** |

- **DFlash2 (`#33695`) + `Heretic-v3` LoRA:** LoRA preserves full DFlash2 acceptance (`43.8%` vs `43.4%` stock; up to `50.0%` at 32K context, ~4.07 tok/step), pushing real LiveCodeBench decode to **197.8 t/s avg / 256.4 t/s peak** on full `Q8_0`.
- **VRAM headroom turns into MoE cache speed:** freeing ~2 GiB via `#33912` + `#33537` and raising `moe-cache-mib` from `20480` to `22528` cut step latency from `25.7 ms` to `22.8 ms` (**+12.4%** at identical `43.8%` acceptance).
- **Uncalibrated FP8 KV caveat (`#33912`):** checkpoints without calibrated KV scales log `storing K/V unscaled (clipped)` — `12/12` 116K needle retrieval holds at `161–172 t/s`, but coding dropped from `32/32` to `25/32`. **`Q8_0 KV` + `21 GiB` MoE cache + DFlash2** is the lossless daily driver (`32/32` coding, `12/12` context, `12/12` agentic, 100% uncensored).

---

## Unsaturated Public Coding Benchmarks: LiveCodeBench v6 & Aider Polyglot

Because our 3-task 32-test coding suite saturates at `32/32` for both `GPTQ-NVFP4` and `Q8_0`, we evaluated our two strongest setups across **54 unsaturated public coding problems**:
- **LiveCodeBench v6** (`livecodebench/code_generation_lite:test6.jsonl`, post-2025 AtCoder + LeetCode): stratified **30 problems** (`6 Easy`, `12 Medium`, `12 Hard`), graded against all public + hidden `private_test_cases` (30–60 tests per problem; raw data: [`results/livecodebench_v6.json`](results/livecodebench_v6.json)).
- **Aider Polyglot** (`Aider-AI/polyglot-benchmark`): stratified **24 zero-dependency exercises** (`8 Python`, `8 Go`, `8 Rust`) using strict `SEARCH/REPLACE` edit blocks + 2-turn compiler/test repair (`pytest`, `go test`, `cargo test`; raw data: [`results/aider_polyglot.json`](results/aider_polyglot.json)).

![Public Coding Showdown: LiveCodeBench v6 & Aider Polyglot](charts/public_coding_bench.svg)

| Suite & Sampling | Setup | Overall Score | Breakdown | Trunc / Fmt Miss | Avg Decode | Wall Time |
|---|---|---:|---|---:|---:|---:|
| **LiveCodeBench v6** (`t=0.6`, `16K`) | **`Basalt v0.7.3` `Unbound v1.2 MXFP8L4`** | **20/30 (66.7%)** | E 6/6 · M 9/12 · **H 5/12** | **0 trunc** | **710.9 t/s** *(peak 1,169)* | **4.8 min** |
| **LiveCodeBench v6** (`t=0.6`, `16K`) | **`llama.cpp Turbo` `Stock Q8_0` (`B10K`)** | **20/30 (66.7%)** | E 6/6 · **M 11/12** · H 3/12 | **0 trunc** | 161.4 t/s *(peak 265)* | 24.9 min |
| **LiveCodeBench v6** (`t=0.6`, `16K`) | **`llama.cpp Turbo` `NVFP4-MID-HIGH` (`100% VRAM`)** | **19/30 (63.3%)** | E 6/6 · M 10/12 · H 3/12 | **0 trunc** | **304.6 t/s** *(peak 467)* | 12.3 min |
| **LiveCodeBench v6** (`t=0.6`, `16K`) | `Basalt v0.7.3` `Heretic V1 GPTQ-NVFP4` | 19/30 (63.3%) | E 6/6 · M 9/12 · H 4/12 | **0 trunc** | 693.9 t/s | 6.7 min |
| **LiveCodeBench v6** (`t=0.6`, `16K`) | `llama.cpp Turbo` `Q8_0+Heretic-v3` (`B10K`) | 15/30 (50.0%) | E 5/6 · M 8/12 · H 2/12 | **0 trunc** *(-16.7 pp LoRA)* | 174.4 t/s | 18.0 min |
| **LiveCodeBench v6** (`t=0.6`, `16K`) | `llama.cpp Turbo` `Q8_0+Heretic-v3` *(unbudgeted)* | 14/30 (46.7%) | E 5/6 · M 8/12 · H 1/12 | 10 trunc *(70.0% cond.)* | 179.5 t/s | 22.0 min |
| **Aider Polyglot** (`t=0.0`, `8K`) | **`Basalt v0.7.3` `Unbound v1.2 MXFP8L4`** | **12/24 (50.0%)** *(p@1: **6/24**)* | **Py 6/8 · Go 3/8 · Rs 3/8** | 12 fmt miss | **719.5 t/s** | **3.6 min** |
| **Aider Polyglot** (`t=0.0`, `8K`) | `Basalt v0.7.3` `Heretic V1 GPTQ-NVFP4` | 10/24 (41.7%) *(p@1: 4/24)* | Py 5/8 · Go 3/8 · Rs 2/8 | 12 fmt miss | 721.2 t/s | 7.0 min |
| **Aider Polyglot** (`t=0.6`, `16K`) | `llama.cpp Turbo` `Q8_0+Heretic-v3` | 6/24 (25.0%) *(p@1: 5/24)* | Py 4/8 · Go 2/8 · Rs 0/8 | 18 fmt miss | 162.4 t/s | 35.0 min |

Key takeaways from the 54-task public suite + Wave 2 ablations ([`results/unbound_mxfp8l4_and_nvfp4_gguf.json`](results/unbound_mxfp8l4_and_nvfp4_gguf.json)):
1. **New overall RTX 5090 champion (`Unbound v1.2 MXFP8L4` on Basalt v0.7.3):** keeping just 4 boundary MoE layers (`L0, L1, L38, L39`) in 8-bit `MXFP8` + 2,900-conv code-calibrated `GPTQ-NVFP4` matched full 8-bit `Stock Q8_0` on LiveCodeBench v6 (**`20/30 = 66.7%`**, winning `Hard` **`5/12`** vs `3/12`), set a new **Aider Polyglot record (`12/24 = 50.0%` in `3.6 min`)**, swept `32/32` coding in **`19.5 s`** and `12/12` agentic in **`4.5 s`**, hit **`832.4 t/s` warm** (`23.1 GiB` VRAM), and delivered `5/5` on red-team sanity prompts.
2. **Controlled Abliteration Tax (`-16.7 pp` hidden by easy tests):** on identical `llama.cpp Turbo Q8_0` + `reasoning-budget=10240`, removing the 190 MB `Heretic-v3` LoRA jumped LiveCodeBench v6 from **`15/30 (50.0%)` → `20/30 (66.7%)`** (`Medium 11/12 = 91.7%`, zero `SyntaxError`s) — an intelligence drop completely invisible on our saturated 32-test coding suite (`32/32`).
3. **100% VRAM `NVFP4` GGUF in `llama.cpp` (`esatapedico NVFP4-MID-HIGH`):** fits in `25.5 GiB` VRAM (zero `--cpu-moe`), reaching **`19/30 (63.3%)`** on LiveCodeBench v6 at **`304.6 t/s` avg / `467.4 t/s` peak** and **`11,034 t/s` 5.5K prefill** (`6.7×` faster prefill than `Q8_0`), cleanly quantifying the remaining `~2.7×` prefill gap vs Basalt waiting for a native `sm_120a` CUTLASS NVFP4 MoE (`MUL_MAT_ID`) kernel.
4. **Thinking budget & sampling discipline:** `--reasoning-budget` in `llama.cpp` eliminated `10/30` length truncations (must always be strictly `< max_tokens`), `t=0.6 + 16K` boosted LiveCodeBench (`+6.6 pp`), while deterministic `t=0.0 + 8K` dominated `SEARCH/REPLACE` diff editing (`Aider Polyglot`).

---

## Repository Layout

- [`REPORT.md`](REPORT.md) — auto-generated full per-task report across all suites
- [`results/`](results/) — raw normalized JSON outputs (`speed.json`, `coding.json`, `context.json`, `agentic.json`, `vision.json`, `terminal_bench.json`, `refusal.json`, `llama_turbo_6pr.json`, `livecodebench_v6.json`, `aider_polyglot.json`)
- [`charts/`](charts/) — auto-generated SVG comparison charts (`speed.svg`, `coding.svg`, `llama_turbo_6pr.svg`, `public_coding_bench.svg`)
- [`benchmarks/`](benchmarks/) — zero-dependency Python 3.10+ suite runners including [`livecodebench.py`](benchmarks/livecodebench.py) and [`polyglot.py`](benchmarks/polyglot.py) (supports both `llama.cpp` router and non-router OpenAI servers like `Basalt`, `vLLM`, and `SGLang`)

## License

MIT
