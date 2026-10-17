# Joyner GLM-5.3-Flash and Ornith 35B GPU Benchmark

**Date:** October 16, 2026, 22:39–22:57 EDT.  
**Host:** Joyner, AMD Radeon AI PRO R9700 (gfx1201, Vulkan1, nominal 32 GiB VRAM), Samsung 9100 PRO Gen5 NVMe, approximately 14 GiB system RAM.  
**Baseline:** Live GPU inference on Tailscale ports 18320 and 18321 (both remained HTTP 200). No production server, routing, credential, or AssistX admission changes.

## GLM-5.3-Flash: full pinned checkpoint complete and independently verified

- Hugging Face source: `zai-org/GLM-5.3-Flash`, source commit `46a050bec13002ad29ee795c16e61cf4fa3c4a9c`.
- Converted model directory: `/srv/joyner-gen5/models/glm53_colibri_i4`.
- Converter finished successfully at **22:21:26 EDT**.
- Exactly **62 of 62** shards and SHA-256 manifest entries, 194,727,394,184 total bytes.
- Independently recalculated SHA-256 on all 62 files, four hash workers, **zero mismatches**; 55.07 s elapsed, **3.536 decimal GB/s combined read-and-hash throughput**. This includes CPU hashing, not just storage I/O.
- Verification receipt: `receipts/glm53_full_sha256_verification_20261016.json`. Verification source: `benchmarks/verify_glm53_all_shards.py`.

### GLM full-model inference smoke tests — currently NO-GO

Compiled local Colibri binary with Vulkan, `c/glm53`, attempting 1–2 output tokens and an explicitly bounded resident GPU expert tier. The complete model did **not** generate tokens.

1. First attempt: transient unit `joyner-glm53-smoke-bench.service`; `MemoryMax=11G`, swap disabled, `COLI_VULKAN=1`, `COLI_VK_DEV=1`, `COLI_VK_TIER_GB=4`, `GLM53_EXPERT_GB=0.25`. Systemd reported `oom-kill` after about 36.5 s, 6.1 GiB cgroup resident peak. GPU had not initialized.
2. Second attempt: transient unit `joyner-glm53-smoke-swapbound.service`; `MemoryMax=6G`, `MemorySwapMax=2G`, `COLI_VK_TIER_GB=2`, `GLM53_EXPERT_GB=0.05`. It hit ~5.5 GB host memory and the full 2 GiB swap limit with the loader still busy, and was deliberately stopped before further host memory pressure. No GPU execution or tokens were observed.

**Source-level root cause:** `c/glm53.c:model_load_range` eagerly allocates and loads all resident dense matrices, the head/embedding, and the optional vision tower *before* Vulkan initializes (`coli_vk_init_env_tier`, `g53c_start`). Host-to-device transfer and release happen only afterward. The spare host RAM is ~6 GiB, insufficient for this eager-load peak. Reducing expert-cache size alone cannot fix a pre-GPU memory spike. The model is fully available but **GLM generated tokens/sec is unmeasured and must not be invented**.

Next engineering gate: incrementally load and place resident matrices on Vulkan without retaining all of them simultaneously on host, with atomic failure behavior and tests; alternatively validate on a host with much more RAM. Avoid disabling existing serving endpoints to free memory without operator approval.

## Ornith 1.5 — verified source transfer and real R9700 MoE benchmarks

- Source: x1-370 LM Studio cache, `mudler/Ornith-1.5-35B-A3B-APEX-MTP-GGUF`.
- Destination: `/srv/joyner-gen5/models/fleet-candidates/ornith-1.5-35b/Ornith-1.5-35B-A3B-APEX-MTP-Quality.gguf`.
- Weights: **23,718,411,552 bytes**, **Q6_K**, `qwen35moe`, llama.cpp reports **35.51B parameters** and **22.08 GiB** GGUF file weights.
- x1 and Joyner SHA-256 match: `c83373e4c502c6d4929339406ffbb1f442598b153a3ade02b628752e00a282fd`; published from `.partial` only after verifying. Model's `SHA256SUMS` lives beside the final GGUF.
- Inference: `llama-bench` `106a9139a (2501)`, device **Vulkan1 (gfx1201)**, flash attention on, `--fit-target 8192` reserving GPU free space, `-ngl 99`, three CPU threads, memory-capped transient scopes. Existing production GPU endpoints remained healthy.

### Benchmarks (three repetitions per 512/128 test)

| Workload | Batch256/ubatch128 | Batch512/ubatch512 | Change |
|---|---:|---:|---:|
| Prompt processing 512 tokens | 1,238.19 ± 32.22 tokens/s | **2,228.89 ± 280.73 tokens/s** | **+80.0%** |
| Generation 128 tokens | 111.55 ± 5.17 tokens/s | **111.69 ± 4.79 tokens/s** | essentially unchanged |
| Combined 512 prompt + 128 generation | 416.66 ± 8.90 tokens/s | **493.47 ± 9.09 tokens/s** | **+18.4%** |

Initial 64-prompt / 32-generation baseline: **442.12 ± 10.19 prompt tokens/s**, **91.56 ± 11.03 generated tokens/s**. Small tests have higher relative variability.

Raw logs: `receipts/ornith_vulkan1_initial_20261016.log`, `receipts/ornith_context512_20261016.log`, `receipts/ornith_context512_optimized_20261016.log`.  
Repeatability script: `benchmarks/run_ornith_safe.sh`, including file-size, filesystem UUID and SHA-256 checks.

### Actual HTTP streaming test (temporary localhost-only canary)

Temporary `llama-server` bound strictly to `127.0.0.1:18422`, *no external network exposure*, no production API keys, no AssistX routing changes, memory cap 6 GiB RAM, 0 swap; serving model `bench-ornith35b`, `ctx-size 4096`, `batch 512`, `ubatch 512`, Vulkan1, flash attention on, `fit-target 8192`. Server was stopped after testing, and port verified closed.

| HTTP streaming workload | Short prompts | Longer unique prompts |
|---|---:|---:|
| Independent timed requests | 5 | 3 |
| Input tokens | 39 each | 1,749 each |
| Output tokens | 96 each | 96 each |
| Median TTFT | **184.1 ms** | **857.6 ms** |
| Median total response time | **1.03 s** | **1.71 s** |
| Median decoding speed | **113.64 tokens/s** | **112.51 tokens/s** |
| Completed streaming requests | 5/5 | 3/3 |

Raw JSON receipt: `receipts/ornith_http_canary_20261016.json`. Runner: `benchmarks/ornith_http_bench.py`. Generated text was not evaluated for semantic correctness—only nonempty streams, token counts, and completion. No concurrency, sustained service, or production authorization proven.

The server logged ~20 warnings of unused `blk.40`/next-token-head tensors; therefore any MTP speculative-decoding support is **unverified** and must not be assumed active.

## Safety/readiness

At the final check, temporary Ornith API port 18422 was **closed**, transient benchmark jobs completed, production ports 18320 and 18321 both returned HTTP 200, and GLM conversion had completed successfully. AssistX admission/production routing remained unchanged.

**Promotion gates:** real quality/correctness tests, multi-user latency and GPU headroom under concurrent production load, authenticated service smoke, rollback rehearsal and operational approval. Separately implement memory-safe incremental Colibri Vulkan resident weight loading before attempting more full GLM inference on this 14 GiB host.
