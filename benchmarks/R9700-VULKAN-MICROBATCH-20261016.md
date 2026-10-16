# Joyner R9700 — Vulkan Model Optimization Benchmarks

**Date:** October 16, 2026 (EDT)  
**Execution:** Joyner Tailscale node (AMD Radeon AI PRO R9700 gfx1201 / `Vulkan1`, 32 GiB VRAM).  
**Inference binary:** `/home/joyner/fleet-gpu/llama-vulkan/bin/llama-bench` build `106a9139a (2501)`.  
**Existing GPU services:** preserved on :18320 and :18321 (authenticated), no service restart or production routing modification.  
**Safety:** each benchmark was run separately within memory-capped systemd scopes; Colibri's separate GLM conversion was never paused.  
**Command defaults unless noted:** `-dev Vulkan1 -ngl 99 -t 3 -fa on`.  
**Important:** `pp2048` and `tg256` are separate llama-bench tests. The `pp2048+tg256` test exercises them together. Figures are local GPU runtime results, not production API throughput.

## Qwen2 tool-calling model — 3.09B FP16, 5.75 GiB

File: `/home/joyner/fleet-gpu/models/toolcall-v5-3b-combined-r2-f16.gguf`.

### Flash attention (batch 256, microbatch 128)

| Flash attention | pp2048 t/s | tg256 t/s |
|---|---:|---:|
| Off | 3,267.24 ± 77.54 | 88.69 ± 0.20 |
| On | **3,652.63 ± 23.26** | **90.21 ± 0.00** |

Flash attention helps prefill on this model. It is a separate backend-specific optimization, not direct evidence for Colibri.

### Tuning batch and microbatch (flash attention on)

| Batch | Microbatch | pp2048 t/s | tg256 t/s |
|---:|---:|---:|---:|
| 512 | 128 | 3,703.45 ± 6.39 | 90.19 ± 0.01 |
| 512 | 256 | 5,642.01 ± 38.31 | 90.03 ± 0.01 |
| **512** | **512** | **6,450.47 ± 218.37** | 89.77 ± 0.30 |
| 1024 | 512 | 5,853.23 ± 576.18 | 88.02 ± 0.31 |
| 1024 | 1024 | 6,028.47 ± 735.34 | 87.36 ± 0.11 |
| 2048 | 2048 | 5,636.28 ± 816.00 | 87.37 ± 0.06 |

The 1024/2048 results were slower and more variable than 512/512. Testing larger values did not improve performance.

### A–B–B–A repeatability (batch 512, FA on)

| Run | Microbatch | pp2048 t/s | tg256 t/s |
|---|---:|---:|---:|
| A1 | 128 | 3,684.37 ± 4.08 | 90.16 ± 0.00 |
| B1 | 512 | 6,633.16 ± 61.50 | 90.17 ± 0.05 |
| B2 | 512 | 6,594.03 ± 82.81 | 89.95 ± 0.12 |
| A2 | 128 | 3,695.11 ± 12.64 | 89.83 ± 0.17 |

Mean prefill: ub128 ~3,689.74 tok/s, ub512 ~6,613.60 tok/s (**+79.2%**); decode essentially unchanged.

### Combined benchmark (same run processes prompt then generates)

`llama-bench -pg 2048,256 -b 512 -fa on -r 2`.

| Microbatch | combined pp2048+tg256 t/s | (2048 + 256) / t/s |
|---:|---:|---:|
| 128 | 648.98 ± 0.24 | 3.55 s |
| **512** | **682.33 ± 3.50** | **3.38 s** |

Combined speedup **+5.1%**; reduced elapsed time ~0.17 s for the benchmark's one prompt + one completion. This is a more meaningful estimate of single-request benefit than standalone prefill speed, though it is not a true remote API measurement.

### Earlier context sweep

| Workload | pp tok/s | tg tok/s |
|---|---:|---:|
| `-p 128 -n 64`, batch256 ub128 | 3,000.41 ± 56.86 | 88.31 ± 0.56 |
| `-p 512 -n 128`, batch256 ub128 | 3,428.79 ± 98.48 | 89.42 ± 0.42 |
| `-p 2048 -n 256`, batch256 ub128 | 3,443.89 ± 79.53 | 88.42 ± 0.73 |

**Recommended evaluation-only profile:** Vulkan1, GPU layers 99, flash attention on, batch 512, microbatch 512, three CPU threads. No production service flags changed.

## MiniCPM5 — 1.08B Q4_K_M, 651.29 MiB

File: `/home/joyner/fleet-gpu/models/MiniCPM5-1B-Q4_K_M.gguf`.  
Benchmark: `-p 2048 -n 256 -b 512 -fa on -r 3`.

| Microbatch | pp2048 t/s | tg256 t/s |
|---:|---:|---:|
| **128** | **14,041.49 ± 1,497.90** | **469.76 ± 0.07** |
| 256 | 12,279.49 ± 755.68 | 459.87 ± 14.77 |
| 512 | 13,630.30 ± 117.43 | 455.34 ± 22.58 |

The 1B result does **not** support automatically adopting the 3B microbatch setting across the fleet. MiniCPM variance is higher; the conservative evaluation-only candidate is ub128 pending a repeated A/B and production API canary.

## Colibri GLM-5.3-Flash status and limits

At the end of the benchmarking session the **pinned, integrity-checked Colibri conversion** is continuing, most recently **11 of 62** shards verified. The streaming writer repaired an earlier out-of-memory failure, and these GPU benchmark runs did not interrupt conversion.

**There is no real GLM-5.3-Flash tokens/sec figure yet.** Do not extrapolate the 1B or 3B llama.cpp measurements to GLM-5.3 MoE. Previous GLM expert-read sweep favored two simultaneous 4-MiB direct-I/O reads at ~12.61 GB/s; Colibri end-to-end stream latency and cache hit ratios remain unmeasured.

**Deployment holds:** no changes to either running llama-server; no AssistX model admission; no archive-security exceptions. Promote settings only after model-specific authenticated API canaries, thermal/memory observation, and rollback proof.
