#!/usr/bin/env python3
"""Read-only pinned GLM checkpoint conversion-stage throughput report."""
import json, re, statistics, time
from pathlib import Path
ROOT=Path("/home/joyner/provider-r9700/colibri-glm53-eval")
LOG=ROOT/"receipts/conversion.log"
PAT=re.compile(r"\[(\d+)/(\d+)\]\s+(model-\d+-of-\d+\.safetensors)\s+dl\s+(\d+)s\s+conv\s+(\d+)s\s+out\s+([0-9.]+)\s+GB\s+experts\s+(\d+)")
def main():
    lines=LOG.read_text(errors="replace").splitlines()
    records=[]
    for line in lines:
        m=PAT.search(line)
        if not m:continue
        ordinal,total,name,dl,conv,out,experts=m.groups()
        records.append({"shard":name,"download_s":int(dl),"conversion_s":int(conv),
                        "output_gb":float(out),"expert_tensors":int(experts)})
    assert len(records)>=3
    # First shard following cold-start differs and initial resume shard reused an
    # existing source; use fresh, positive-duration downloads only.
    measured=[r for r in records if r["download_s"]>=60]
    assert len(measured)>=3
    for r in measured:
        r["output_gb_per_s"]=round(r["output_gb"]/r["conversion_s"],4)
        r["total_phase_s"]=r["download_s"]+r["conversion_s"]
    def stats(key):
        values=[r[key] for r in measured]
        return {"n":len(values),"median":round(statistics.median(values),3),
                "min":round(min(values),3),"max":round(max(values),3)}
    manifest=json.loads((Path("/srv/joyner-gen5/models/glm53_colibri_i4")/".converted.json").read_text())
    summary={"timestamp_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
             "verified_shards":len(manifest),"logged_conversion_records":len(records),
             "fresh_download_and_conversion_shards":len(measured),
             "source_model":"zai-org/GLM-5.3-Flash@46a050bec13002ad29ee795c16e61cf4fa3c4a9c",
             "download_s":stats("download_s"),
             "conversion_s":stats("conversion_s"),
             "converted_gb":stats("output_gb"),
             "converted_output_gb_per_s":stats("output_gb_per_s"),
             "phase_elapsed_s":stats("total_phase_s"),
             "notes":["download_s measures complete shard fetch, not network-only HTTP payload receipt",
                      "converted_gb is output size, not source size",
                      "no concurrency inferred, excludes resume-fast reused source shard",
                      "conversion is ongoing; not a full model inference measurement"],
             "records":measured}
    path=ROOT/"receipts/glm53_conversion_stage_rates_20261016.json"
    path.write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps({k:v for k,v in summary.items() if k!="records"},indent=2))
if __name__=="__main__":
    main()
