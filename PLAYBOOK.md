# Hybrid GPU+RAM Tuning Playbook (`llama.cpp`)

Practical starting points for running large sparse MoE and dense GGUF models across **GPU VRAM + host DDR4/DDR5 RAM** using `llama.cpp` router mode.

## 1. VRAM Budget Formula (Hybrid MoE)

```text
Available MoE Cache (MiB) ≈ Total VRAM
                           - Shared/Dense Layers + Embeddings (~2–5 GB)
                           - KV Cache (ctx_size × cache_type_k/v)
                           - Optional mmproj (~0.8–1.5 GB) + Draft/MTP (~0.5–2.4 GB)
                           - OS / Compute Buffer Headroom (1.5 GB desktop / 0.5 GB headless)
```

### Reference Starting Budgets (`ctx-size = 131072`, `q8_0` KV cache)

| GPU VRAM | Host RAM | Practical Max GGUF Size | Starting `--moe-cache-mib` | Notes |
|---:|---:|---:|---:|---|
| **32 GB** (RTX 5090) | 64–128 GB DDR5 | ~65–75 GB (on 64 GB RAM) | `18432–20480` (`21504` headless) | Fits 35B–80B MoE at Q4–Q8 or 120B MoE at Q3 |
| **24 GB** (RTX 3090/4090) | 64 GB DDR5 | ~55–65 GB | `11264–14336` | Use `q8_0` or `q4_0` KV cache; test `65536` ctx if tight |
| **16 GB** (RTX 4080/5080) | 64 GB DDR5 | ~45–55 GB | `6144–8192` | Disable `mmproj` when text-only to recover ~1 GB |

## 2. Dynamic MoE Cache vs Static Layer Splitting

- **Prefer `--cpu-moe --moe-cache-mib <N>` over `-ncmoe <K>`:** static splitting pins entire layers to CPU regardless of token routing frequency. Dynamic LRU caching keeps the hottest experts across *all* layers on the GPU, often doubling sustained decode throughput after the first warmup request.
- **Expect a cold first turn:** after loading a model, request #1 populates the GPU expert cache (typically 35–50% slower in decode and 2–3× slower in prefill). Always report both **cold** and **warm** speeds.
- **Tune `--moe-cache-cpu-share` and `-t` together (especially on dual-CCD CPUs like Ryzen 9 9950X3D):** when a routed expert misses the GPU cache, `0.0` transfers it over PCIe to GPU, while `1.0` computes misses directly on the CPU from host DDR5 RAM. On a dual-CCD Ryzen 9 9950X3D (16 physical cores, 8 per CCD), setting **`threads = 8`** (single CCD, avoiding cross-CCD Infinity Fabric stalls) paired with **`moe-cache-cpu-share = 1.0`** lifted warm `Qwen4-35B-Q8` decode from `136.0 t/s` (`t=16, share=0.0`) to **`146.4 t/s`** (+7.6%) and cold decode from `72.2` to **`77.1 t/s`** at identical VRAM usage, whereas mixed splits (`share=0.25–0.50` at `t=16`) dropped to `115 t/s`.

## 3. Speculative Decoding (`MTP` / `dspark` / `eagle3`)

- MTP / draft sidecars typically consume **0.5–2.4 GB VRAM** and can boost warm decode by **+15–30%** when acceptance is high.
- Always sweep `--spec-draft-n-max` (`off / 1 / 2 / 3 / 4`): too high a draft length tanks acceptance and adds verification overhead, regressing speed back to autoregressive baseline.
- On tight VRAM budgets, compare **MTP ON** vs **MTP OFF + larger `--moe-cache-mib`** (using the freed ~2 GB for hot experts).

## 4. KV Cache & Batching Pitfalls

- `cache-type-k = q8_0` and `cache-type-v = q8_0` with `flash-attn = on` halved KV memory with **zero retrieval degradation up to 116K tokens** in our reference tests.
- Keep `batch-size = 8192` and `ubatch-size = 2048` as the baseline. Larger `ubatch-size` (e.g. `4096`) expands scratch buffers and can silently trigger WDDM Shared GPU Memory spill on Windows.
- Always enable **XMP / EXPO** in BIOS for DDR5 RAM — moving from JEDEC 4800 MT/s to 6000 MT/s directly lifts cold MoE and host-resident engram bandwidth.
