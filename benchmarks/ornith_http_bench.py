#!/usr/bin/env python3
import hashlib,json,math,statistics,time,urllib.request
from pathlib import Path
HOST="http://127.0.0.1:18422"
ROOT=Path("/home/joyner/provider-r9700/colibri-glm53-eval/receipts")
def ask(prompt,max_tokens=96):
    data=json.dumps({"model":"bench-ornith35b","messages":[{"role":"user","content":prompt}],
    "temperature":0,"stream":True,"stream_options":{"include_usage":True},"max_tokens":max_tokens}).encode()
    req=urllib.request.Request(HOST+"/v1/chat/completions",data=data,headers={"Content-Type":"application/json"})
    start=time.perf_counter();first=None;parts=[];usage={};ended=False;finish=""
    with urllib.request.urlopen(req,timeout=65) as res:
        assert res.status==200
        for raw in res:
            if not raw.startswith(b"data: "):continue
            payload=raw[6:].strip()
            if payload==b"[DONE]":ended=True;break
            msg=json.loads(payload)
            if msg.get("usage"):usage=msg["usage"]
            for c in msg.get("choices",[]):
                chunk=c.get("delta") or {}
                fragment=chunk.get("content") or chunk.get("reasoning_content") or ""
                if fragment:
                    if first is None:first=time.perf_counter()
                    parts.append(fragment)
                if c.get("finish_reason"):finish=c["finish_reason"]
    done=time.perf_counter()
    text="".join(parts)
    output=usage.get("completion_tokens",0)
    assert ended and first and output>0 and text.strip(),{"ended":ended,"output":output,"parts":len(parts)}
    return {"ttft_ms":round((first-start)*1000,1),"elapsed_s":round(done-start,3),
       "output_tokens":output,"prompt_tokens":usage.get("prompt_tokens",0),
       "tokens_per_second":round(output/(done-first),2) if done>first else 0,
       "text_sha256":hashlib.sha256(text.encode()).hexdigest(),"text_chars":len(text),"finish":finish}
def test(case,count,long):
    rows=[]
    for i in range(count):
        prefix=f"Independent benchmark {case}-{i:04d}."
        prompt=prefix+" Count integers from 1 to 100, one number per line, with no explanation."
        if long:
            lines=[f"Note {j:02d}: glazing dimensions and frame tolerances must be checked before shipment. " for j in range(90)]
            prompt=prefix+" Read these notes, then count integers from 1 to 100 with one number per line. "+" ".join(lines)
        rows.append(ask(prompt))
    def median(k):return round(statistics.median(r[k] for r in rows),2)
    return {"case":case,"trials":rows,
         "summary":{"count":count,"input_tokens":rows[0]["prompt_tokens"],"ttft_ms_p50":median("ttft_ms"),
         "request_s_p50":median("elapsed_s"),"decode_tps_p50":median("tokens_per_second"),
         "completion_tokens_each":[r["output_tokens"] for r in rows]}}
def main():
    with urllib.request.urlopen(HOST+"/health",timeout=5) as res:assert res.status==200
    with urllib.request.urlopen(HOST+"/v1/models",timeout=5) as res:
        assert json.load(res)["data"][0]["id"]=="bench-ornith35b"
    warm=ask("Warmup test: count to twenty.",16)
    results=[test("short",5,False),test("long",3,True)]
    result={"date":"2026-10-16","node":"joyner","gpu":"R9700 Vulkan1",
        "model":"Ornith 1.5 35B-A3B, Q6_K",
        "service":"localhost-only ephemeral noauth canary, not production",
        "weights_sha256":"c83373e4c502c6d4929339406ffbb1f442598b153a3ade02b628752e00a282fd",
        "settings":{"batch":512,"ubatch":512,"flash_attn":"on","ctx":4096,"parallel":1,"fit_target_MiB":8192},
        "warmup_status":"passed","cases":results}
    path=ROOT/"ornith_http_canary_20261016.json"
    path.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"receipt":str(path),"summary":[x["summary"] for x in results]},indent=2))
if __name__=="__main__":main()
