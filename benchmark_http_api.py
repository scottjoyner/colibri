#!/usr/bin/env python3
"""Read-only authenticated llama.cpp endpoint latency benchmark.

Secret is read locally from a mode-restricted service key file, never logged,
persisted, or included in any report. No service lifecycle actions.
"""
import argparse
import json
import math
import pathlib
import statistics
import time
import urllib.error
import urllib.request

ROOT=pathlib.Path("/home/joyner/provider-r9700/colibri-glm53-eval")
PROMPT="List every integer from 1 to 200 on a separate line. After that, start again at one. Output only numbers, one per line."
def request(url,key,body=None,timeout=45):
    headers=({"Authorization":"Bearer "+key} if key else {})
    if body is not None:headers["Content-Type"]="application/json"
    req=urllib.request.Request(url,headers=headers,data=(json.dumps(body).encode() if body is not None else None))
    return urllib.request.urlopen(req,timeout=timeout)
def check(port,key):
    with request(f"http://127.0.0.1:{port}/health",key,None,10) as r: health=r.status
    with request(f"http://127.0.0.1:{port}/v1/models",key,None,10) as r:
        obj=json.load(r); models=obj.get("data",[])
    if health!=200 or not models:raise RuntimeError(f"service {port} not healthy/model not loaded")
    return models[0]["id"]
def benchmark_prompt(run_id,long_prompt):
    nonce=f"Reference test {run_id:03d}. "
    if not long_prompt:
        return nonce+PROMPT
    # Deterministic, unique-from-start prompts avoid trivial server-side prefix reuse.
    rows=[
        f"Line {i:03d}: The aluminum and glass assembly follows the factory routing plan; track gasket fit, pane thickness, order verification, packaging, quality assurance, measurement, and installation scheduling."
        for i in range(75)
    ]
    return nonce+"The following reference notes are background only. After reading, output a numbered list of integers from one to two hundred, one per line. Do not mention the notes.\n"+"\n".join(rows)

def one(port,key,model,max_tokens,stream=True,prompt_text=PROMPT):
    payload={"model":model,"messages":[{"role":"user","content":prompt_text}],"temperature":0,
            "max_tokens":max_tokens,"stream":stream}
    if stream:payload["stream_options"]={"include_usage":True}
    t0=time.perf_counter();first=None;usage={};chunks=0;got_done=False;finish=None
    with request(f"http://127.0.0.1:{port}/v1/chat/completions",key,payload,60) as response:
        if response.status!=200:raise RuntimeError("unexpected HTTP status")
        if not stream:
            result=json.load(response)
            usage=result.get("usage",{})
            finish=result.get("choices",[{}])[0].get("finish_reason")
        else:
            for line in response:
                if not line.startswith(b"data: "):continue
                data=line[6:].strip()
                if data==b"[DONE]":got_done=True;break
                try: obj=json.loads(data)
                except ValueError:continue
                if obj.get("usage"):usage=obj["usage"]
                for choice in obj.get("choices",[]):
                    delta=choice.get("delta") or {}
                    if (delta.get("content") or delta.get("reasoning_content") or choice.get("text")):
                        if first is None:first=time.perf_counter()-t0
                        chunks+=1
                    if choice.get("finish_reason"):finish=choice["finish_reason"]
    elapsed=time.perf_counter()-t0
    count=usage.get("completion_tokens") or 0
    if stream and (not got_done or first is None):raise RuntimeError("no completed SSE output stream")
    if count<=0:raise RuntimeError("server did not return usage; refuse inferred TPS")
    return {"elapsed_s":round(elapsed,4),"ttft_s":round(first,4) if first is not None else None,
            "completion_tokens":count,"prompt_tokens":usage.get("prompt_tokens"),
            "output_tps":round(count/(elapsed-first),2) if first is not None and elapsed>first else None,
            "total_request_tps":round(count/elapsed,2),"finish_reason":finish,"chunks":chunks}
def p(values,pct):
    vals=sorted(values)
    return vals[max(0,min(len(vals)-1,math.ceil(len(vals)*pct)-1))]
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--port",type=int,required=True)
    ap.add_argument("--key-file");ap.add_argument("--loopback-noauth",action="store_true");ap.add_argument("--trials",type=int,default=5)
    ap.add_argument("--tokens",type=int,default=128)
    ap.add_argument("--long-prompt",action="store_true")
    ap.add_argument("--out",type=pathlib.Path)
    a=ap.parse_args()
    if a.port not in (18320,18321,18421):ap.error("port not in approved benchmarking roster")
    if not (1<=a.trials<=8 and 16<=a.tokens<=256):ap.error("trials/tokens out of safe range")
    if a.loopback_noauth:
        if a.port!=18421 or a.key_file:ap.error("no-auth mode restricted to isolated localhost canary port")
        key=""
    else:
        if not a.key_file:ap.error("missing key-file for authenticated live service")
        keypath=pathlib.Path(a.key_file)
        if not keypath.is_file() or not keypath.is_relative_to(pathlib.Path("/home/joyner/.config/fleet-gpu")):
            ap.error("invalid key file path")
        key=keypath.read_text().strip()
        if len(key)<8:raise RuntimeError("key missing")
    model=check(a.port,key)
    warm=one(a.port,key,model,16,stream=True,prompt_text=benchmark_prompt(999,a.long_prompt))
    rows=[one(a.port,key,model,a.tokens,stream=True,
              prompt_text=benchmark_prompt(i,a.long_prompt)) for i in range(a.trials)]
    duration=[v["elapsed_s"] for v in rows];ttft=[v["ttft_s"] for v in rows]
    output=[v["output_tps"] for v in rows]
    result={"timestamp_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
            "host":"joyner","target_port":a.port,"model":model,
            "api":("loopback-only uncredentialed canary streaming" if a.loopback_noauth else "authenticated streaming"),
            "test_config":{"temperature":0,"max_tokens":a.tokens,"trials":a.trials,"warmup_tokens":16,"long_unique_prompt":a.long_prompt},
            "warmup":{"status":"PASS","completion_tokens":warm["completion_tokens"]},
            "summary":{"elapsed_p50_s":round(statistics.median(duration),4),
                       "elapsed_p95_s":round(p(duration,.95),4),
                       "ttft_p50_ms":round(statistics.median(ttft)*1000,1),
                       "ttft_p95_ms":round(p(ttft,.95)*1000,1),
                       "decode_tps_median":round(statistics.median(output),2),
                       "decode_tps_range":[min(output),max(output)]},
            "trials":rows}
    if a.out:
        if not a.out.is_relative_to(ROOT/"receipts"):raise RuntimeError("unsafe receipt path")
        a.out.parent.mkdir(parents=True,exist_ok=True)
        a.out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
