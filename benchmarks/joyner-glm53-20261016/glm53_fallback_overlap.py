#!/usr/bin/env python3
"""Small, operator-only overlapping Lenovo CPU response-attribution check.

Local synthetic labels are NOT authenticated users or cryptographic
request ownership. No router changes, credentials, production promotion.
Only the already-running 127.0.0.1:1234 pinned Lenovo CPU model.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import re
from pathlib import Path
import time
from urllib.request import Request,build_opener,HTTPRedirectHandler

from glm53_fallback_steady import (
    HOST,MODEL,BINARY_SHA,resource_witness,pid_witness,
    binary_witness,assert_known_model,MAX_TOTAL_SECONDS
)

EXPECTED=(("A","ORANGE"),("B","PURPLE"))
MAX_PAIRS=4
MAX_TOKENS=8
TIMEOUT_S=12.0

class DenyRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args):return None

def answer(role:str,word:str,*,opener=None,clock=time.monotonic)->dict:
    if (role,word) not in EXPECTED:raise ValueError("NO_GO unapproved synthetic label")
    opener=opener or build_opener(DenyRedirect())
    payload={"model":MODEL,"messages":[{"role":"user","content":
             "Reply with only the uppercase word "+word+"."}],
             "max_tokens":MAX_TOKENS,"temperature":0,"stream":False}
    req=Request(HOST+"/v1/chat/completions",
                data=json.dumps(payload,separators=(",",":")).encode(),
                headers={"Content-Type":"application/json","Accept":"application/json"},
                method="POST")
    start=clock()
    with opener.open(req,timeout=TIMEOUT_S) as res:
        if res.status!=200:raise RuntimeError("NO_GO invalid response status")
        raw=res.read(65537)
    elapsed=clock()-start
    if len(raw)>65536:raise RuntimeError("NO_GO oversized response")
    body=json.loads(raw)
    choices=body.get("choices")
    usage=body.get("usage")
    if (body.get("model")!=MODEL or not isinstance(choices,list) or len(choices)!=1 or
        not isinstance(choices[0],dict) or
        not isinstance(choices[0].get("message"),dict) or
        choices[0].get("finish_reason") not in ("stop","length") or
        not isinstance(usage,dict) or
        type(usage.get("completion_tokens")) is not int or
        not 1<=usage["completion_tokens"]<=MAX_TOKENS or
        not math.isfinite(elapsed) or not 0<=elapsed<=TIMEOUT_S):
        raise RuntimeError("NO_GO invalid or incomplete model response")
    content=choices[0]["message"].get("content")
    if not isinstance(content,str) or not content.strip():
        raise RuntimeError("NO_GO missing completion text")
    # Records are payload-free; does the model answer each synthetic prompt
    # correctly and refrain from emitting the other concurrent keyword?
    terms=set(re.findall(r"[A-Z]+",content.upper()))
    own=word in terms
    other=next(x for _,x in EXPECTED if x!=word)
    crossed=other in terms
    return {"role":role,"latency_ms":round(elapsed*1000,2),
            "generated_tokens":usage["completion_tokens"],
            "expected_keyword_found":own,
            "cross_prompt_keyword_found":crossed}

def verify_pair(*,executor=ThreadPoolExecutor,fn=answer)->list[dict]:
    with executor(max_workers=2) as pool:
        tasks=[pool.submit(fn,role,word) for role,word in EXPECTED]
        return [x.result(timeout=TIMEOUT_S+2) for x in tasks]

def evaluate(*,pairs:int,run:bool=False,
             resources=resource_witness,pid=pid_witness,
             binary=binary_witness,catalog=assert_known_model,
             pair_fn=verify_pair,clock=time.monotonic)->dict:
    if type(pairs) is not int or not 1<=pairs<=MAX_PAIRS:
        raise ValueError("NO_GO invalid pair count")
    result={"schema":1,"model":MODEL,"pairs_requested":pairs,
            "pairs_completed":0,"failed_pairs":0,"results":[],
            "status":"HOLD" if run else "PLAN_ONLY",
            "reason":"explicit_run_flag_required" if not run else "not_started",
            "authentic_principals_verified":False,
            "per_user_delegation_verified":False,
            "model_equivalent_to_glm53":False,
            "failover_authorized":False,"eligible_for_dispatch":False}
    if not run:return result
    started=clock()
    try:
        pid0=pid()
        digest=binary(pid0)
        result["binary_sha256"]=digest
        if digest!=BINARY_SHA:
            result["reason"]="running_binary_identity_changed"
            return result
        catalog()
        for i in range(pairs):
            if clock()-started>MAX_TOTAL_SECONDS:
                result["reason"]="wall_clock_limit"
                break
            if pid()!=pid0 or resources().get("resource_ok") is not True:
                result["reason"]="process_or_memory_headroom_changed"
                break
            items=pair_fn()
            if (len(items)!=2 or
                {x.get("role") for x in items}!={"A","B"}):
                result["reason"]="unexpected_response_attribution"
                break
            success=all(x.get("expected_keyword_found") is True and
                        x.get("cross_prompt_keyword_found") is False for x in items)
            result["results"].append({"pair":i,"responses":items,"keyword_checks_pass":success})
            result["pairs_completed"]+=1
            if not success:
                result["failed_pairs"]+=1
                result["reason"]="keyword_attribution_quality_failure"
                break
        if result["pairs_completed"]==pairs and result["failed_pairs"]==0:
            result["reason"]="bounded_synthetic_overlap_passed_not_user_isolation"
    except (OSError,ValueError,TypeError,RuntimeError,TimeoutError,
            json.JSONDecodeError) as e:
        result["reason"]="test_exception_"+type(e).__name__
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--pairs",type=int,default=3)
    parser.add_argument("--run",action="store_true")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    r=evaluate(pairs=args.pairs,run=args.run)
    body=json.dumps(r,indent=2,sort_keys=True)+"\n"
    if args.output:
        if not args.output.is_absolute() or args.output.is_symlink():
            raise SystemExit("NO_GO output destination")
        fd=os.open(args.output,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,"w") as out:out.write(body)
    else:print(body,end="")
    return 0 if not args.run or (r["pairs_completed"]==args.pairs and
                                 r["failed_pairs"]==0) else 2

if __name__=="__main__":raise SystemExit(main())
