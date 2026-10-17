#!/usr/bin/env bash
set -Eeuo pipefail
base=/home/joyner/provider-r9700/colibri-glm53-eval
bin=/home/joyner/fleet-gpu/llama-vulkan/bin
dir=/srv/joyner-gen5/models/fleet-candidates/ornith-1.5-35b
name=Ornith-1.5-35B-A3B-APEX-MTP-Quality.gguf
model="$dir/$name"
test -f "$model"
test ! -L "$model"
test -r "$dir/SHA256SUMS"
test "$(stat -c %s "$model")" = 23718411552
test "$(findmnt -no UUID /srv/joyner-gen5)" = b731381e-20b2-4c44-84a2-251b73970db1
test "$(sha256sum "$model" | awk '{print $1}')" = "$(awk '{print $1}' "$dir/SHA256SUMS")"
for port in 18320 18321; do
  curl -m 3 -sf -o /dev/null "http://100.83.215.83:$port/health"
done
echo "VERIFIED $(date -Is) source_bytes=$(stat -c %s "$model") sha256=$(awk '{print $1}' "$dir/SHA256SUMS")"
echo "BENCH_START $(date -Is) mode=Vulkan1 fitt8192 n_gpu_layers=99"
# Memory bounds apply to the isolated benchmark process, not to production.
systemd-run --user --scope --quiet --property=MemoryHigh=4G --property=MemoryMax=6G --property=MemorySwapMax=0 --property=CPUWeight=25 --property=IOWeight=25 \
  /usr/bin/timeout 150s /usr/bin/env LD_LIBRARY_PATH="$bin" "$bin/llama-bench" \
  -m "$model" -dev Vulkan1 -ngl 99 -fitt 8192 -fa on -p 64 -n 32 -r 2 -t 3 -b 128 -ub 128 -o md
echo "BENCH_DONE $(date -Is)"
for port in 18320 18321; do
  curl -m 3 -sf -o /dev/null "http://100.83.215.83:$port/health"
done
echo "PRODUCTION_GPU_SERVICES_HEALTHY"
