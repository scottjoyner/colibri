#!/usr/bin/env python3
"""Read-only, memory-bounded independent SHA256 verification of pinned GLM 5.3."""
import concurrent.futures,hashlib,json,pathlib,time
BASE=pathlib.Path("/srv/joyner-gen5/models/glm53_colibri_i4")
RECEIPTS=pathlib.Path("/home/joyner/provider-r9700/colibri-glm53-eval/receipts")
REPO="zai-org/GLM-5.3-Flash"
REV="46a050bec13002ad29ee795c16e61cf4fa3c4a9c"
def one(entry):
    name,expected=entry
    if not name.startswith("model-") or not name.endswith(".safetensors") or "/" in name:raise ValueError(name)
    p=BASE/name
    if not p.is_file() or p.is_symlink():raise ValueError("unsafe shard")
    h=hashlib.sha256(); size=0
    with p.open("rb",buffering=8<<20) as f:
        while True:
            buf=f.read(4<<20)
            if not buf:break
            h.update(buf);size+=len(buf)
    return {"shard":name,"bytes":size,"sha256_verified":h.hexdigest()==expected}
def main():
    prov=json.loads((BASE/".source-revision.json").read_text())
    if prov!={"repo":REPO,"revision":REV}:raise SystemExit("checkpoint pin mismatch")
    done=json.loads((BASE/".converted.json").read_text())
    expected=json.loads((BASE/".converted-sha256.json").read_text())
    if len(done)!=62 or set(done)!=set(expected):raise SystemExit("incomplete checkpoint")
    start=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(one,sorted(expected.items())))
    elapsed=time.monotonic()-start
    ok=all(r["sha256_verified"] for r in rows)
    size=sum(r["bytes"] for r in rows)
    result={"source":REPO,"revision":REV,"shards":len(rows),
            "all_sha256_verified":ok,"bytes_read":size,
            "verification_elapsed_s":round(elapsed,2),
            "aggregate_read_and_hash_GBps":round(size/elapsed/1e9,3),
            "workers":4,"missing_or_mismatched":[r["shard"] for r in rows if not r["sha256_verified"]]}
    output=RECEIPTS/"glm53_full_sha256_verification_20261016.json"
    output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2),flush=True)
    if not ok:raise SystemExit(8)
if __name__=="__main__":main()
