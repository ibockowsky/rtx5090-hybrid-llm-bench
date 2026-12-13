# Hybrid GPU+RAM Benchmark Report

**Hardware / Runtime:** RTX 5090 32 GB · Ryzen 9 9950X3D (16C) · 64 GB DDR5-6000 · llama.cpp b12970

## Unified Leaderboard

| Model | Warm Decode | Prefill (5.5K) | VRAM | Coding (32) | Context Needles | Agentic (12) | Vision (16) | Terminal-Bench |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ggml-org/Qwen4-35B-A3B-GGUF:Q8_0` | 146.4 t/s | 1,656 t/s | 30.3/31.8 GiB | 32/32 (193s) | 12/12 (@110 t/s) | 12/12 (0 err) | 16/16 | 5/10 (50%) |
| `unsloth/Inkling-2-Mini-GGUF:UD-Q8_K_XL` | 183.3 t/s | 5,091 t/s | 29.2/31.8 GiB | 18/32 (274s) | 12/12 (@137 t/s) | 11/12 (0 err) | 16/16 | — |
| `unsloth/Qwen3.8-27B-GGUF:UD-Q6_K_XL` | 113.2 t/s | 3,427 t/s | 31.4/31.8 GiB | 10/32 (465s) | 12/12 (@123 t/s) | 12/12 (0 err) | 16/16 | — |
| `ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF:Q8_0` | 223.4 t/s | 3,956 t/s | 30.8/31.8 GiB | 8/32 (299s) | 12/12 (@172 t/s) | 10/12 (0 err) | — | — |
| `sandpies/Qwen4-35B-A3B-Heretic-GPTQ-NVFP4-DFlash2 (Basalt v0.7.3)` | 757.0 t/s | 32,736 t/s | 23.2/31.8 GiB | 32/32 (52s) | 12/12 (@740 t/s) | 12/12 (0 err) | 16/16 | — |
| `jesdga/Qwen4-35B-A3B-NVFP4-DFlash2 (Basalt v0.7.3)` | 751.2 t/s | 32,582 t/s | 22.7/31.8 GiB | 25/32 (43s) | 12/12 (@745 t/s) | 12/12 (0 err) | 16/16 | — |
| `ggml-org/Qwen4-35B-A3B-GGUF:Q8_0 + Heretic-v3 LoRA (llama.cpp b13219)` | 129.9 t/s | 1,492 t/s | 30.8/31.8 GiB | 32/32 (91s) | 12/12 (@132 t/s) | 12/12 (0 err) | 15/16 | — |

## Speed & Prefill

![Speed comparison](charts/speed.svg)

## Isolated Coding (32 Unit Tests)

![Coding benchmark](charts/coding.svg)
