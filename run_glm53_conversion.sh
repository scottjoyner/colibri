#!/usr/bin/env bash
# Joyner-only; pinned full GLM-5.3-Flash Colibri conversion. No routing changes.
set -Eeuo pipefail
umask 077
base=/home/joyner/provider-r9700/colibri-glm53-eval
target=/srv/joyner-gen5/models/glm53_colibri_i4
uuid=b731381e-20b2-4c44-84a2-251b73970db1
revision=46a050bec13002ad29ee795c16e61cf4fa3c4a9c
logdir="$base/receipts"
mkdir -p "$logdir"
exec 9>"$logdir/converter.lock"
flock -n 9 || { echo 'STOP: another converter owns lock'; exit 11; }
fail() { echo "STOP: $*" >&2; exit 3; }
assert_disk() {
  [[ "$(id -un)" == joyner ]] || fail 'wrong account'
  [[ "$(findmnt -nr -T /srv/joyner-gen5 -o SOURCE)" == /dev/nvme0n1 ]] || fail 'wrong filesystem mount source'
  [[ "$(findmnt -nr -T /srv/joyner-gen5 -o FSTYPE)" == ext4 ]] || fail 'wrong filesystem'
  [[ "$(lsblk -dn -o UUID /dev/nvme0n1 | tr -d ' ')" == "$uuid" ]] || fail 'SSD UUID differs'
  [[ -w /srv/joyner-gen5/models ]] || fail 'destination not writable'
  local bytes
  bytes="$(df -B1 --output=avail /srv/joyner-gen5 | tail -1 | tr -d ' ')"
  (( bytes > 100000000000 )) || fail 'less than 100GB disk headroom'
}
assert_disk
[[ -x "$base/c/glm53" ]] || fail 'Colibri runtime absent'
[[ -e "$base/c/tools/convert_glm53_pinned.py" ]] || fail 'pinned converter absent'
git -C "$base" merge-base --is-ancestor 29c5d86 HEAD || fail 'pinned converter base commit missing'
git -C "$base" diff --quiet HEAD -- c/tools/convert_glm53_pinned.py || fail 'pinned converter has uncommitted changes'
export PYTHONPATH="$base/.testdeps"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export COLI_STREAMING_CONVERT=1
export OMP_NUM_THREADS=3
export OPENBLAS_NUM_THREADS=2
py=/home/joyner/provider-r9700/.venv/bin/python
converter="$base/c/tools/convert_glm53_pinned.py"
if [[ "${1:-}" == "--preflight" ]]; then echo PREFLIGHT_OK; exit 0; fi
echo "START $(date -Is) commit=$revision fs=/dev/nvme0n1"
"$py" "$converter" --repo zai-org/GLM-5.3-Flash --revision "$revision" --outdir "$target" --limit-shards 1 --min-free-gb 100 --min-free-c-gb 0
echo "FIRST_SHARD_CONVERTED $(date -Is)"
assert_disk
"$py" - "$target" <<'PY_VERIFY'
import hashlib,json,sys
from pathlib import Path
from safetensors import safe_open
target=Path(sys.argv[1])
done=json.loads((target/".converted.json").read_text())
hashes=json.loads((target/".converted-sha256.json").read_text())
assert len(done)>=1 and set(done)==set(hashes), (len(done),len(hashes))
first="model-00001-of-00062.safetensors"
assert first in done, "missing first shard"
path=target/first
h=hashlib.sha256()
with path.open('rb') as f:
    for chunk in iter(lambda:f.read(8<<20),b''): h.update(chunk)
assert h.hexdigest()==hashes[first]
with safe_open(path,framework="pt",device="cpu") as f:
    keys=list(f.keys())
    assert keys and all(f.get_slice(k).get_shape() for k in keys)
print(f"FIRST_SHARD_SHA256_OK converted_tensors={len(keys)} bytes={path.stat().st_size}")
PY_VERIFY
echo "FIRST_SHARD_VERIFIED $(date -Is)"
# Continue remaining shards only after first-shard custody validation.
assert_disk
"$py" "$converter" --repo zai-org/GLM-5.3-Flash --revision "$revision" --outdir "$target" --min-free-gb 100 --min-free-c-gb 0
echo "ALL_SHARDS_CONVERTED $(date -Is)"
assert_disk
"$py" - "$target" <<'PY_VERIFY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
done=json.loads((p/".converted.json").read_text())
hashes=json.loads((p/".converted-sha256.json").read_text())
assert len(done)==62 and set(done)==set(hashes)
print(f"PASS verified shards={len(done)} output_bytes={sum((p/x).stat().st_size for x in done)}")
PY_VERIFY
