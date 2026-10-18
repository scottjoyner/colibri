#!/usr/bin/env python3
"""Conservative operator-triggered model execution qualification (NOT admission).

Runs *on the candidate worker*, only to fixed IPv4-loopback endpoints.
Pure preflight GETs are default. A single nonstreaming 1-token POST requires
an explicit operator option, a healthy node resource floor, one loaded
catalog ID, and a specifically named active systemd user service.

Results are observations, not signed source attestation, model
compatibility, owner-bound execution, failover, or approval.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Any
from urllib.request import Request, build_opener, HTTPRedirectHandler
from urllib.error import HTTPError,URLError

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):return None

OPENER=build_opener(NoRedirect())
PROFILE={
    "lenovo-lfm-cpu":("127.0.0.1",1234,"fleet-cpu.service"),
    "lenovo-ling-specialist":("127.0.0.1",1236,"fleet-igpu.service"),
    "destroyer-k2-1b":("127.0.0.1",1235,"k2-1b.service"),
    "destroyer-ornith":("127.0.0.1",1236,"ornith-35b.service"),
}
MODEL_NAME={
    "lenovo-lfm-cpu":"lenovo-lfm-cpu",
    "lenovo-ling-specialist":"lenovo-ling-specialist",
    "destroyer-k2-1b":"k2-1b",
    "destroyer-ornith":"destroyer-ornith",
}
MIN_RAM_KIB=2*1024*1024
MIN_SWAP_FREE_KIB=512*1024
MAX_PSI_AVG10=0.0
MAX_BODY=65536
TIMEOUT=12

def ram_state(meminfo:str,pressure:str)->dict[str,Any]:
    mem={}
    for line in meminfo.splitlines():
        if ":" not in line:continue
        key,rest=line.split(":",1)
        if key in ("MemAvailable","SwapFree"):
            x=rest.strip().split()
            if len(x)<2 or x[1]!="kB":raise ValueError("NO_GO memory units")
            mem[key]=int(x[0])
    if set(mem)!={"MemAvailable","SwapFree"}:raise ValueError("NO_GO missing memory witness")
    full=next((line for line in pressure.splitlines() if line.startswith("full ")),None)
    if full is None:raise ValueError("NO_GO absent full PSI")
    items={}
    for part in full.split()[1:]:
        k,_,v=part.partition("=")
        items[k]=v
    psi=float(items["avg10"])
    if not math.isfinite(psi) or psi<0:raise ValueError("NO_GO bad PSI")
    return {"ram_kib":mem["MemAvailable"],"swap_free_kib":mem["SwapFree"],
            "full_psi_avg10":psi,
            "resource_ok":mem["MemAvailable"]>=MIN_RAM_KIB and
               mem["SwapFree"]>=MIN_SWAP_FREE_KIB and psi<=MAX_PSI_AVG10}

def local_resources()->dict:
    return ram_state(Path("/proc/meminfo").read_text(),Path("/proc/pressure/memory").read_text())

def user_service_active(name:str)->bool:
    if name not in (x[2] for x in PROFILE.values()):raise ValueError("NO_GO unknown service")
    try:
        p=subprocess.run(["systemctl","--user","is-active",name],
                         capture_output=True,text=True,timeout=3,check=False)
        return p.returncode==0 and p.stdout.strip()=="active"
    except (OSError,subprocess.TimeoutExpired):return False

def fetch_json(url:str,*,data:bytes|None=None,timeout:float=TIMEOUT,
               opener=OPENER)->dict:
    if not (0<timeout<=TIMEOUT):raise ValueError("NO_GO timeout exceeds bound")
    # URLs are constructed internally from the pinned PROFILE, never caller input.
    method="POST" if data is not None else "GET"
    req=Request(url,data=data,headers={"Content-Type":"application/json",
                                     "Accept":"application/json"},method=method)
    with opener.open(req,timeout=timeout) as r:
        if r.status!=200:raise ValueError("NO_GO HTTP response not 200")
        raw=r.read(MAX_BODY+1)
    if len(raw)>MAX_BODY:raise ValueError("NO_GO excessive HTTP body")
    x=json.loads(raw)
    if not isinstance(x,dict):raise ValueError("NO_GO nonobject response")
    return x

def qualify(profile:str,*,execute:bool=False,clock=time.monotonic,
            resources=local_resources,service_active=user_service_active,
            fetch=fetch_json)->dict:
    if profile not in PROFILE:raise ValueError("NO_GO unregistered local profile")
    host,port,service=PROFILE[profile]
    model=MODEL_NAME[profile]
    base=f"http://{host}:{port}"
    receipt={"schema":1,"profile":profile,"model_id":model,
             "service":service,"endpoint_loopback_only":True,
             "observed_at_utc":datetime.now(timezone.utc).isoformat(),
             "model_catalog_listed":False,"one_token_generated":False,
             "operator_requested_generation":execute,
             "admission_verified":False,"model_compatible_with_glm53":False,
             "owner_bound_execution_verified":False,
             "eligible_for_dispatch":False,"failover_authorized":False,
             "decision":"HOLD","reason":"NO_GO"}
    try:
        w=resources()
        receipt["resource_witness"]=w
        if w.get("resource_ok") is not True:
            receipt["reason"]="insufficient_ram_swap_or_psi_headroom"
            return receipt
        if not service_active(service):
            receipt["reason"]="pinned_user_service_not_active"
            return receipt
        health=fetch(base+"/health")
        if not (health.get("status")=="ok" or health.get("healthy") is True) or (
            health.get("healthy") is False or
            health.get("status") in ("unhealthy","error","failed","down")):
            receipt["reason"]="health_explicitly_unhealthy"
            return receipt
        listed=fetch(base+"/v1/models").get("data")
        if not isinstance(listed,list) or not any(
            isinstance(m,dict) and m.get("id")==model for m in listed):
            receipt["reason"]="model_catalog_absent_or_mismatch"
            return receipt
        receipt["model_catalog_listed"]=True
        if not execute:
            receipt["reason"]="generation_not_requested"
            return receipt
        payload={"model":model,"messages":[{"role":"user","content":"Reply with OK."}],
                 "max_tokens":1,"temperature":0,"stream":False}
        start=clock()
        generated=fetch(base+"/v1/chat/completions",
                        data=json.dumps(payload,separators=(",",":")).encode())
        elapsed=clock()-start
        choices=generated.get("choices")
        match=(generated.get("model")==model and
               isinstance(choices,list) and len(choices)==1 and
               isinstance(choices[0],dict) and
               choices[0].get("finish_reason") in ("stop","length") and
               isinstance(choices[0].get("message"),dict) and
               isinstance(choices[0]["message"].get("content"),str) and
               len(choices[0]["message"]["content"])>0)
        usage=generated.get("usage") or {}
        token=usage.get("completion_tokens") if isinstance(usage,dict) else None
        if not (match and type(token) is int and token==1 and
                0<=elapsed<=TIMEOUT):
            receipt["reason"]="incomplete_or_mismatched_generation"
            return receipt
        receipt["one_token_generated"]=True
        receipt["wall_ms"]=round(elapsed*1000,2)
        receipt["observed_completion_tokens"]=1
        receipt["reason"]="generation_observed_but_identity_and_admission_unverified"
        return receipt
    except (OSError,ValueError,TypeError,KeyError,json.JSONDecodeError,
            HTTPError,URLError,subprocess.TimeoutExpired) as exc:
        receipt["reason"]="probe_failure_"+type(exc).__name__
        return receipt

def main()->int:
    ap=argparse.ArgumentParser()
    ap.add_argument("--profile",choices=sorted(PROFILE),required=True)
    ap.add_argument("--allow-one-token-generation",action="store_true")
    ap.add_argument("--out",type=Path)
    args=ap.parse_args()
    result=qualify(args.profile,execute=args.allow_one_token_generation)
    body=json.dumps(result,indent=2,sort_keys=True)+"\n"
    if args.out:
        if not args.out.is_absolute() or args.out.is_symlink():raise SystemExit("NO_GO unsafe output path")
        fd=os.open(args.out,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,"w") as out:out.write(body)
    else:print(body,end="")
    return 0 if result["one_token_generated"] or not args.allow_one_token_generation else 2

if __name__=="__main__":
    raise SystemExit(main())
