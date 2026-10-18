#!/usr/bin/env python3
"""Operator-triggered *isolated* Lenovo LFM CPU continuous-service trial.

No change to routing, credentials or service state; traffic is loopback only.
Default is plan-only. Max 16 sequential, short synthetic completions.
Fail-closed on binary drift, process restart, RAM/swap/PSI pressure or a
missing model; evidence is payload-free. This NEVER authorizes admission.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time
from urllib.error import URLError, HTTPError
from urllib.request import Request, build_opener, HTTPRedirectHandler

MODEL="lenovo-lfm-cpu"
SERVICE="fleet-cpu.service"
HOST="http://127.0.0.1:1234"
BINARY_SHA="56195f47a71aa24c1b89f07c14a510c7b1749cc8c519a0174a4116706a2eea50"
MAX_RUNS=16
MAX_TOKENS=8
MAX_TOTAL_SECONDS=180
PER_REQUEST_SECONDS=15
MIN_RAM_KIB=2*1024*1024
MIN_SWAP_FREE_KIB=512*1024
# Zero memory PSI full avg10 is intentionally conservative for a 24/7
# candidate sharing a tiny workstation with an iGPU service.
MAX_PSI=0.0

class DenyRedirect(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,url):return None

def resource_witness(*,mem_path=Path("/proc/meminfo"),
                     psi_path=Path("/proc/pressure/memory"))->dict:
    from glm53_fallback_qualify import ram_state
    return ram_state(mem_path.read_text(),psi_path.read_text())

def pid_witness(*,command_runner=subprocess.run)->int:
    p=command_runner(["systemctl","--user","show",SERVICE,
                      "--property=MainPID","--value"],
                     capture_output=True,text=True,timeout=3,check=False)
    if p.returncode!=0 or not p.stdout.strip().isdigit():
        raise RuntimeError("NO_GO service PID unavailable")
    pid=int(p.stdout.strip())
    if pid<2:raise RuntimeError("NO_GO inactive model service")
    return pid

def binary_witness(pid:int,*,sha_path=None)->str:
    target=Path(f"/proc/{pid}/exe") if sha_path is None else Path(sha_path)
    if not target.is_file():raise RuntimeError("NO_GO missing running executable")
    hash_=hashlib.sha256()
    with target.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            hash_.update(chunk)
    return hash_.hexdigest()

def safe_to_continue(w:dict,*,expected_pid:int,current_pid:int)->tuple[bool,str]:
    if current_pid!=expected_pid:
        return False,"process_restarted_or_replaced"
    if w.get("resource_ok") is not True:
        return False,"ram_swap_or_psi_pressure"
    return True,"ok"

def assert_known_model(*,opener=None)->None:
    opener=opener or build_opener(DenyRedirect())
    req=Request(HOST+"/v1/models",headers={"Accept":"application/json"})
    with opener.open(req,timeout=3) as res:
        if res.status!=200:raise RuntimeError("NO_GO catalog HTTP")
        raw=res.read(32769)
    if len(raw)>32768:raise RuntimeError("NO_GO model catalog too large")
    models=json.loads(raw).get("data")
    if not isinstance(models,list) or not any(
        isinstance(m,dict) and m.get("id")==MODEL for m in models):
        raise RuntimeError("NO_GO exact model not reported")

PROMPTS=(
    "Reply with three words describing a blue sky.",
    "Provide a short synonym for quick.",
    "Name one planet in the solar system.",
    "What is 2 plus 3? Answer with one number.",
    "In one phrase, describe the purpose of a firewall.",
    "Give one word for a very large ocean wave.",
    "Name a basic unit of computer storage.",
    "Complete: The opposite of north is",
)

def decode(index:int, *,tokens:int,opener=None,clock=time.monotonic)->dict:
    opener=opener or build_opener(DenyRedirect())
    request_data={"model":MODEL,
                  "messages":[{"role":"user","content":PROMPTS[index%len(PROMPTS)]}],
                  "temperature":0,"stream":False,"max_tokens":tokens}
    payload=json.dumps(request_data,separators=(",",":")).encode()
    req=Request(HOST+"/v1/chat/completions",data=payload,
                headers={"Content-Type":"application/json",
                         "Accept":"application/json"},method="POST")
    start=clock()
    with opener.open(req,timeout=PER_REQUEST_SECONDS) as res:
        if res.status!=200:raise RuntimeError("NO_GO generation HTTP")
        raw=res.read(65537)
    wall=clock()-start
    if len(raw)>65536:raise RuntimeError("NO_GO oversized response")
    record=json.loads(raw)
    choices=record.get("choices")
    usage=record.get("usage")
    if (record.get("model")!=MODEL or
        not isinstance(choices,list) or len(choices)!=1 or
        not isinstance(choices[0],dict) or
        choices[0].get("finish_reason") not in ("stop","length") or
        not isinstance(choices[0].get("message"),dict) or
        not isinstance(choices[0]["message"].get("content"),str) or
        len(choices[0]["message"]["content"])==0 or
        not isinstance(usage,dict) or
        type(usage.get("completion_tokens")) is not int or
        not 1<=usage["completion_tokens"]<=tokens or
        not math.isfinite(wall) or wall<0 or wall>PER_REQUEST_SECONDS):
        raise RuntimeError("NO_GO incomplete or wrong-model reply")
    return {"index":index,"wall_ms":round(wall*1000,2),
            "tokens":usage["completion_tokens"],
            "finish_reason":choices[0]["finish_reason"],
            "model_matched":True}

def evaluate(*,runs:int,tokens:int,execute:bool=False,
             resources=resource_witness,pid_supplier=pid_witness,
             binary_supplier=binary_witness,
             catalogue=assert_known_model,
             generate=decode,clock=time.monotonic)->dict:
    if type(runs) is not int or type(tokens) is not int or (
        not 1<=runs<=MAX_RUNS or not 1<=tokens<=MAX_TOKENS):
        raise ValueError("NO_GO invalid bounded trial size")
    receipt={"schema":1,"profile":MODEL,"requested_runs":runs,"max_tokens":tokens,
             "completed_runs":0,"observed_completion_tokens":0,
             "results":[],"p50_wall_ms":None,"p95_wall_ms":None,
             "tokens_per_wall_second":None,
             "status":"PLAN_ONLY" if not execute else "HOLD",
             "reason":"not_started" if execute else "explicit_run_flag_required",
             "dispatch_authorized":False,"model_admitted":False,
             "user_identity_proven":False,"client_compatibility_proven":False}
    if not execute:return receipt
    t0=clock()
    try:
        ref=pid_supplier()
        sha=binary_supplier(ref)
        receipt["binary_sha256"]=sha
        receipt["pid_at_start"]=ref
        if sha!=BINARY_SHA:
            receipt["reason"]="running_binary_fingerprint_changed"
            return receipt
        catalogue()
        errors=[]
        for idx in range(runs):
            if clock()-t0>MAX_TOTAL_SECONDS:
                receipt["reason"]="trial_wall_clock_limit"
                break
            w=resources()
            pid=pid_supplier()
            proceed,why=safe_to_continue(w,expected_pid=ref,current_pid=pid)
            if not proceed:
                receipt["reason"]=why
                break
            try:
                point=generate(idx,tokens=tokens)
                receipt["results"].append(point)
            except (OSError,RuntimeError,ValueError,TypeError,
                    HTTPError,URLError,TimeoutError,json.JSONDecodeError) as exc:
                errors.append({"index":idx,"error_type":type(exc).__name__})
                receipt["reason"]="generation_error"
                break
        receipt["completed_runs"]=len(receipt["results"])
        receipt["observed_completion_tokens"]=sum(x["tokens"] for x in receipt["results"])
        receipt["failures"]=errors
        if receipt["results"]:
            wall=[x["wall_ms"] for x in receipt["results"]]
            receipt["p50_wall_ms"]=round(statistics.median(wall),2)
            p95=sorted(wall)[max(0,math.ceil(.95*len(wall))-1)]
            receipt["p95_wall_ms"]=round(p95,2)
            secs=sum(wall)/1000
            receipt["tokens_per_wall_second"]=round(
                receipt["observed_completion_tokens"]/secs,3) if secs else None
        if receipt["completed_runs"]==runs:
            receipt["reason"]="short_bounded_trial_completed_not_production_soak"
        return receipt
    except (OSError,RuntimeError,ValueError,TypeError,
            subprocess.TimeoutExpired,json.JSONDecodeError) as exc:
        receipt["reason"]="preflight_"+type(exc).__name__
        return receipt

def main()->int:
    ap=argparse.ArgumentParser()
    ap.add_argument("--runs",type=int,default=12)
    ap.add_argument("--max-tokens",type=int,default=8)
    ap.add_argument("--run",action="store_true")
    ap.add_argument("--output",type=Path)
    a=ap.parse_args()
    data=evaluate(runs=a.runs,tokens=a.max_tokens,execute=a.run)
    body=json.dumps(data,indent=2,sort_keys=True)+"\n"
    if a.output:
        if not a.output.is_absolute() or a.output.is_symlink():
            raise SystemExit("NO_GO unsafe evidence destination")
        fd=os.open(a.output,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,"w") as out:out.write(body)
    else:print(body,end="")
    return 0 if data["completed_runs"]==a.runs or not a.run else 2

if __name__=="__main__":
    raise SystemExit(main())
