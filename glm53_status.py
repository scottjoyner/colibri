#!/usr/bin/env python3
"""Safe read-only Joyner GLM5.3-Flash Colibri conversion status; no model bytes/secrets."""
import json, os, subprocess, time
from pathlib import Path

MODEL = Path("/srv/joyner-gen5/models/glm53_colibri_i4")
ROOT = Path("/home/joyner/provider-r9700/colibri-glm53-eval")
UNIT = "glm53-colibri-conversion-20261016.service"

def run(*cmd):
    try:
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=4).strip()
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return ""

def read_json(path, fallback):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return fallback

def folder_bytes(path):
    total = 0
    try:
        for child in path.rglob("*"):
            if child.is_file() and not child.is_symlink():
                total += child.stat().st_size
    except OSError:
        pass
    return total

unit = run("systemctl", "--user", "show", UNIT,
    "-p", "ActiveState", "-p", "SubState", "-p", "Result", "--no-pager")
kv = dict(item.split("=", 1) for item in unit.splitlines() if "=" in item)
done = read_json(MODEL / ".converted.json", [])
hashes = read_json(MODEL / ".converted-sha256.json", {})
provenance = read_json(MODEL / ".source-revision.json", {})
source = MODEL / "_src"
partial = folder_bytes(source) if source.is_dir() else 0
log = ROOT / "receipts" / "conversion.log"
if log.is_file():
    lines = log.read_text(errors="replace").splitlines()[-24:]
    milestones = [line.split()[0] for line in lines if line.startswith(("FIRST_SHARD_", "ALL_SHARDS_", "PASS ", "STOP:"))]
else:
    milestones = []
mnt = run("findmnt", "-nr", "-T", "/srv/joyner-gen5", "-o", "SOURCE")
data = {
    "host": run("hostname"),
    "service": UNIT,
    "service_active": kv.get("ActiveState") == "active",
    "service_result": kv.get("Result"),
    "mount_verified": mnt == "/dev/nvme0n1",
    "revision_matches_pin": provenance == {
        "repo": "zai-org/GLM-5.3-Flash",
        "revision": "46a050bec13002ad29ee795c16e61cf4fa3c4a9c",
    },
    "shards_completed": len(done) if isinstance(done, list) else None,
    "expected_shards": 62,
    "hash_manifest_count": len(hashes) if isinstance(hashes, dict) else None,
    "manifest_counts_consistent": isinstance(done, list) and isinstance(hashes, dict) and set(done) == set(hashes),
    "active_source_bytes": partial,
    "milestones_in_recent_log": milestones,
}
print(json.dumps(data, indent=2))
