# Joyner — GLM-5.3-Flash R9700/Gen5 operator runbook (2026-10-16)

## Current evidence
- R9700 is `gfx1201` on PCIe 5.0 x16, reported by Vulkan as GPU1 (discrete).
- Samsung 9100 PRO at `/dev/nvme0n1`, ext4 UUID `b731381e-20b2-4c44-84a2-251b73970db1`, PCIe 5.0 x4; **not mounted**.
- System RAM ~14.75 GiB; Colibri reference real-model test used ~25 GB. No production GLM memory proof.
- Existing authenticated MiniCPM GPU service at `100.83.215.83:18320` remains running; no service changes.
- Pinned Colibri `bf2442915d6e3dd4cdfd2eb9c2a3d2aa44a25850`; Vulkan GLM53 tiny correctness PASS on R9700.
- Quantized expert streaming identical to dequantized tiny reference; GPU tier served 8/24 routed expert uses in an isolated tiny trial.
- GLM serve protocol passed handshake, cancellation, resume and busy-slot checks.
- Official source: `zai-org/GLM-5.3-Flash` revision `46a050bec13002ad29ee795c16e61cf4fa3c4a9c`; 62 shards, 328.337 GB total, 76,108 indexed tensors, zero unknown converter types.
- **This is not real GLM full-model inference. Do not present as AssistX ready.**

## Operator-only prerequisite: Gen5 mount and existing contents
An authorized administrator must review `/home/joyner/provider-r9700/host-setup-as-root.sh`, identify the physical drive and UUID, and inspect filesystem health and existing contents. Do not format the device, change partition tables, or transfer NAS/archive data. Once approved, that existing script mounts the ext4 filesystem at `/srv/joyner-gen5`, creates `models/`, changes fstab, and grants groups to `joyner`. It requires root credentials; no permission bypass.

## One-shard checkpoint experiment (ONLY after approved mount)
```bash
p=/home/joyner/provider-r9700/colibri-glm53-eval
mountpoint -q /srv/joyner-gen5 || exit 2
test "$(findmnt -rn -T /srv/joyner-gen5 -o SOURCE)" = /dev/nvme0n1 || exit 3
test "$(lsblk -dn -o UUID /dev/nvme0n1)" = b731381e-20b2-4c44-84a2-251b73970db1 || exit 4
df -h /srv/joyner-gen5
# This step WILL download ~5.4 GB source and write converted output. It may take significant time.
PYTHONPATH="$p/.testdeps" /home/joyner/provider-r9700/.venv/bin/python \
  "$p/c/tools/convert_glm53_pinned.py" \
  --repo zai-org/GLM-5.3-Flash \
  --revision 46a050bec13002ad29ee795c16e61cf4fa3c4a9c \
  --outdir /srv/joyner-gen5/models/glm53_colibri_i4 \
  --min-free-gb 80 --limit-shards 1
```

Only after auditing this shard's digest, converted tensors and peak RAM, omit `--limit-shards 1` to complete all 62 shards. The converter writes atomic local completed-list/hash manifests, detects mixed revisions, checks source LFS SHA-256, hashes outputs, and validates completed outputs before resume. **No model download or conversion has been launched in this checkpoint.**

## Bounded full-model smoke test (not yet authorized to run)
1. Prove all 62 shards converted and hashes validated; ensure expected output near 195 GB. Keep at least 80 GB drive headroom.
2. Confirm 32 GiB R9700 device-local memory and sufficient free GPU memory, system RSS budget, thermal/IO headroom; keep routing admission disabled.
3. Use only the GPU-authorized `joyner` account, select `COLI_VK_DEV=1` and verify `[VK] ready: ... GFX1201` rather than integrated GPU.
4. Initial knobs to **experiment with**, not performance claims: `COLI_VULKAN=1 COLI_VK_DEV=1 COLI_VK_TIER_GB=8 COLI_VK_TIER_WARM=0 GLM53_BITS=4 GLM53_MAXT=4096 GLM53_EXPERT_GB=0.5 USAGE_SAVE=0 KVSAVE=0 OMP_NUM_THREADS=6`.
5. Compare identical greedy outputs CPU/Vulkan on real short prompts. Capture token latency, bytes per token, NVMe p50/p95/p99, GPU-resident expert fraction, host RSS, swap, VRAM, and any cache evictions. Fail closed on crash, swap growth, incorrect tokens, or OOM.
6. Do not register or auto-load with AssistX/Auto-Router before authenticated catalog/readback, owner-bound receipts, freshness, observer host scoping, fencing, and security review.

## Unrelated holds remain active
- Historical OpenCode archives October 12, 14, 15: preserve originals and current custody/redaction holds.
- x1-370 local-only GPU observer must be host-scoped; do not suppress gfx1201 alarms by weakening fleet checks.
- No NAS mutation, TestFlight/deployment, service restarts, credential inspection, or production route changes are part of this experiment.

## Saved evidence
- `glm53-vulkan-tiny-test.log`: R9700 token equivalence.
- `glm53-streaming-test.log`: quantized streamed experts vs resident reference.
- `glm53-serve-test.log`: serve protocol checks.
- `pinned-gates-test.log`: eight conversion-custody regression tests.
- `c/tools/convert_glm53_pinned.py`: pinned, hash-verified, atomic-manifest conversion variant.
