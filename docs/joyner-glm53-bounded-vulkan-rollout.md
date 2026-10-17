# Joyner GLM-5.3 bounded dense loader — fork rollout (draft)

Owner repo: `scottjoyner/colibri`, branch `feature/joyner-glm53-bounded-vulkan-load-20261016`. This slice was branched from Joyner's **verified** Colibri evaluation commit `587712f`, not upstream `JustVugg/colibri`.

## Incident and evidence

On Joyner (R9700 32 GiB, system RAM ~14 GiB, ~6 GiB spare), Colibri's GLM-5.3 binary failed before Vulkan initialization on its fully SHA-256-verified 194.73 GB/62-shard model. An 11 GiB RAM-cap test was OOM-killed; a smaller 6 GiB RAM + 2 GiB swap test reached the full swap cap and was stopped. No generated tokens. Live inference remained healthy. GLM's `model_load_range()` loads resident dense weights prior to `coli_vk_init_env_tier()`, `g53c_start()`, and `COLI_VK_DENSE_HOST` releasing CPU copies.

The old `load_mat()` holds a full F32 matrix, `st_read_f32_cap()` temporarily holds another raw BF16/FP16 matrix, and `quantize_loaded()` allocates the final quantized output before releasing the F32 matrix. **This increases peak memory even above the accumulated resident weights.**

## Slice 1: bounded matrix staging (implemented, opt-in)

- `GLM53_BOUNDED_DENSE=1` enables a fork-only alternative for GLM-5.3 resident matrices with `GLM53_BITS=4` or `8`.
- Reads at most about 2 MiB F32 worth of complete matrix rows at once. The corresponding raw BF16/FP16/F32 buffer is similarly bounded. Nothing is modified in the source checkpoint.
- Uses the exact legacy `quantize_i4_grouped()` and `quantize_rows()` row quantizers; no change to quantized values, layout, scales, model shapes, tokenization, expert routing, MTP, DSA or KDA.
- Checkpoints with prepacked U8 routed experts continue on the original validated path.
- The `GLM53_BITS=32` path stays on the original loader. Default is unchanged when the opt-in flag is unset.
- A hostile header/type/short-read must be rejected before publishing any quantized result.

**Scope warning:** this reduces **transient** host RAM usage. Persistent CPU-resident weight arrays still accumulate until Vulkan starts. This is NOT a full 14 GiB RAM feasibility fix. It must not be promoted or used as a production admission claim.

## Test gates

- Byte-identical matrix results for BF16, FP16 and F32 source rows, gs64-int4 and int8 fallback, including windows crossing a chunk boundary.
- Negative cases for invalid tensor dtype, wrong declared length, and a truncated file.
- Build default/opt-in. Next: run fixture-level C inference against the exact pretrained reference and the unmodified Joyner binary with `GLM53_BITS=4` and `8`.
- Run bounded host-memory profiling; then implement **incremental Vulkan layer placement and release** as a separate slice with fail-closed fallback/rollback, numerical oracle and full checkpoint canary.

## Reference discipline from k2-mova

`scottjoyner/k2-mova` contains model/oracle and dtype-consistency tests from Strix Halo AIE/ONNX investigation. A successful compilation does **not** establish numerical correctness. Reuse its verification discipline (multiple prompts, absolute/relative logit deltas, negative branches and dtype invariants) rather than assuming AIE2 kernel code is transferable to Vulkan.

## Staged rollout

1. This branch in the owned fork only. No direct upstream changes.
2. Numerical unit cases on x1-370, build/fixture proof on isolated Joyner checkout. No production route/service restart.
3. Real full-model memory experiment only after a **file-backed or incremental offload** mechanism caps persistent RSS; do not repeat the known OOM.
4. Require benchmark receipts for peak RSS, VRAM, first-token latency, cached vs uncached expert bytes, short/long-prompt tokens/sec and source SHA256.
5. Draft PR and explicit opt-in; later operator-approved canary. Production admission HOLD until these tests pass.
