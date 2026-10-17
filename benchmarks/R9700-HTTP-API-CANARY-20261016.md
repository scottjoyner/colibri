# R9700 3B real HTTP canary — benchmark report

October 16, 2026; Joyner, Radeon AI PRO R9700 gfx1201 (Vulkan1), 32 GiB.

## What was tested

Two separately started and stopped llama.cpp HTTP servers served the **same 3.09B FP16 Qwen2 tool-calling GGUF**. The canary was bound to **127.0.0.1:18421 only**, without an API credential. No external access, privileged material, or live production model configuration was used. Each transient server used an **8 GiB systemd MemoryMax** cap, 0 swap, and CPUWeight 25. Each server had a warm-up before timed streaming requests.

| Setting | Original service equivalent | Optimized candidate |
|---|---|---|
| GPU | Vulkan1 (R9700) | Vulkan1 (R9700) |
| Context | 4096 | 4096 |
| Parallel slots | 1 | 1 |
| Threads | 3 | 3 |
| Batch size | 128 | 512 |
| Microbatch size | 128 | 512 |
| Flash attention | auto | on |
| Authentication | None; isolated loopback test only | None; isolated loopback test only |

Model identity: \`toolcall-v5-3b-combined-r2-f16.gguf\`. Tool: \`benchmark_http_api.py\`, local GET \`/health\` and \`/v1/models\`, POST \`/v1/chat/completions\` with \`stream=true\`, \`temperature=0\`, \`max_tokens=128\`, \`stream_options.include_usage=true\`. Each finished stream had 128 chunks and 128 completion tokens by server accounting.

## Observed latency

| Workload | Baseline TTFT p50 | Optimized TTFT p50 | Baseline elapsed p50 | Optimized elapsed p50 |
|---|---:|---:|---:|---:|
| Short prompt; 5 timed requests, 51 input tokens | 16.5 ms | **14.2 ms** (−13.9%) | 1.5097 s | **1.4466 s** (−4.2%) |
| Unique long prompt; 4 timed requests, 2984 input tokens | 900.2 ms | **533.5 ms** (−40.7%) | 2.3785 s | **2.0126 s** (−15.4%) |

The long prompts varied from the first few input tokens to avoid reuse of the entire cached prefix and each yielded exactly 2,984 server-counted prompt tokens. Median streaming decode speed was 86.59 tokens/s original and 86.56 tokens/s optimized, effectively identical. Gains are driven primarily by prefill/TTFT.

## Decision

**Candidate for controlled *future* validation, not deployed:** 3B server on Vulkan1 with flash attention on, \`--batch-size 512 --ubatch-size 512\`.

This is stronger evidence than separate \`llama-bench\` microbatch sweeps: the **15.4% reduction in long-prompt request latency** is observed through real HTTP streaming. However, production promotion still requires an authenticated production canary, rollback proof, concurrency/per-user admission checks, and ongoing conversion interference validation.

## Limitations and safety

- The canary never used production API keys; it was accessible only on Joyner localhost and was **stopped after tests**.
- Only serial requests on warmed single-slot canaries were measured. Not a p95 load/concurrency benchmark.
- The short-prompt trials were identical; they can benefit from prefix reuse. Long-prompt trials used distinct early nonce markers.
- No semantic equivalence check of generated outputs; token/stream/HTTP validations passed.
- The original/optimized comparison changes both microbatch size and flash-attention policy; it does not attribute the HTTP benefit exclusively to one flag.
- Both live inference endpoints remained HTTP 200. GLM-5.3-Flash checkpoint still incomplete (last verified 15/62 shards); **real GLM decoding tokens/sec remains unmeasured**.
- No AssistX admission, live server restart, NAS mutation or archive-security relaxation.

## Audit trail

- Comparison receipt: \`receipts/qwen2_3b_http_canary_comparison_20261016.json\`
- Raw request traces: \`receipts/qwen2_3b_http_canary_default_20261016.json\`, \`receipts/qwen2_3b_http_canary_optimized_20261016.json\`, \`receipts/qwen2_3b_http_long_default_20261016.json\`, and \`receipts/qwen2_3b_http_long_optimized_20261016.json\`.
- Runner: \`benchmark_http_api.py\`
