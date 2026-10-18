#!/usr/bin/env python3
"""Fail-closed, transition-deduplicated two-host availability incident evidence.

Runs on x1 via unprivileged systemd oneshot/timer. NO remote mutation, no
model loading, no admission, no routing, no credential use. Repeated samples
only journal actual transitions and bounded heartbeat receipts.
"""
from __future__ import annotations
import argparse
import fcntl
import json
import os
import subprocess
from pathlib import Path
import stat
import time

from glm53_cross_witness import (
    TAIL_STATE, parse, correlate, read_local, read_xwing,
)
from glm53_outage_observer import (
    _private_directory, _private_regular, _atomic_state,
)

STATE_LIMIT=16384
MAX_JOURNAL=2*1024*1024
HEARTBEAT_SECONDS=3600
SIGNAL_STATES=frozenset({
    "JOYNER_UNREACHABLE_BOTH_NETWORK_PATHS",
    "JOYNER_HEALTH_OR_TRANSPORT_FAILURE_BOTH_PATHS",
    "NETWORK_PATH_DISAGREEMENT",
    "MODEL_GENERATION_UNVERIFIED",
    "NO_QUORUM",
})

def classify(*,now_s:int,local_payload:bytes|None,
             peer_payload:bytes|None)->dict:
    witnesses=[]
    errors=[]
    for host,kind,payload in (
        ("x1-370","TAILNET",local_payload),("xwing","LAN",peer_payload)):
        try:
            witnesses.append(parse(payload,host=host,path_kind=kind,now_s=now_s))
        except (ValueError,TypeError,json.JSONDecodeError):
            errors.append(host)
    result=correlate(witnesses,now_s=now_s)
    result["errors"]=errors
    return result

def transition(previous:dict|None,report:dict,*,now_s:int)->tuple[dict,dict|None]:
    code=report.get("corroboration")
    if code not in SIGNAL_STATES or report.get("decision")!="HOLD" or (
        report.get("failover_authorized") is not False):
        raise ValueError("NO_GO untrusted incident correlation")
    if type(now_s) is not int or now_s<=0:
        raise ValueError("NO_GO bad wall clock")
    if previous is not None:
        last=previous.get("last_epoch_s")
        event_time=previous.get("last_event_epoch_s")
        if (type(last) is not int or type(event_time) is not int or
            now_s<=last or event_time>last or
            previous.get("corroboration") not in SIGNAL_STATES):
            raise ValueError("NO_GO corrupted or replayed incident state")
    changed=previous is None or previous["corroboration"]!=code
    due=previous is None or now_s-previous["last_event_epoch_s"]>=HEARTBEAT_SECONDS
    log_entry=None
    if changed or due:
        log_entry={
            "schema":1,"epoch_s":now_s,"event_type":"transition" if changed else "heartbeat",
            "corroboration":code,"remote_available":False,
            "inference_admitted":False,"failover_authorized":False,
            "decision":"HOLD",
            "independent_observers":len(report.get("witnesses") or []),
            "missing_or_invalid_observers":len(report.get("errors") or []),
        }
    state={
        "schema":1,"last_epoch_s":now_s,
        "last_event_epoch_s":now_s if log_entry else previous["last_event_epoch_s"],
        "corroboration":code,"decision":"HOLD",
        "eligible_for_dispatch":False,"failover_authorized":False,
        "model_loaded_proven":False,
        "transitions":(
            min((previous or {}).get("transitions",0)+1,1000000)
            if changed else (previous or {})["transitions"]),
    }
    return state,log_entry

def record(directory:Path,report:dict,*,now_s:int|None=None)->tuple[dict,dict|None]:
    if now_s is None:now_s=int(time.time())
    _private_directory(directory)
    lock=directory/"coordinator.lock"
    fd=os.open(lock,os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
    try:
        inf=os.fstat(fd)
        if (not stat.S_ISREG(inf.st_mode) or inf.st_uid!=os.getuid() or
            inf.st_nlink!=1 or inf.st_mode&0o077):
            raise ValueError("NO_GO invalid coordinator lock")
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prior=_private_regular(directory/"state.json",max_size=STATE_LIMIT)
        state,event=transition(prior,report,now_s=now_s)
        if event is not None:
            payload=(json.dumps(event,sort_keys=True,separators=(",",":"))+"\n").encode()
            journal=directory/"incidents.jsonl"
            if journal.is_symlink():raise ValueError("NO_GO incident journal symlink")
            out=os.open(journal,os.O_WRONLY|os.O_APPEND|os.O_CREAT|os.O_NOFOLLOW,0o600)
            try:
                j=os.fstat(out)
                if (not stat.S_ISREG(j.st_mode) or j.st_uid!=os.getuid() or
                    j.st_mode&0o077 or j.st_nlink!=1 or
                    j.st_size+len(payload)>MAX_JOURNAL):
                    raise ValueError("NO_GO incident journal unsafe or full")
                if os.write(out,payload)!=len(payload):
                    raise OSError("NO_GO incident journal incomplete write")
                os.fsync(out)
            finally:os.close(out)
        _atomic_state(directory/"state.json",state)
        return state,event
    finally:
        fcntl.flock(fd,fcntl.LOCK_UN)
        os.close(fd)

def inspect(now_s:int)->dict:
    # Errors must not cause a silent "healthy" conclusion. Neither witness
    # delivers authenticated model generation proof.
    local=peer=None
    try:local=read_local(TAIL_STATE)
    except (OSError,ValueError):pass
    try:peer=read_xwing()
    except (OSError,ValueError,RuntimeError,subprocess.TimeoutExpired):pass
    return classify(now_s=now_s,local_payload=local,peer_payload=peer)

def main()->int:
    parser=argparse.ArgumentParser()
    parser.add_argument("--state-dir",required=True,type=Path)
    args=parser.parse_args()
    now=int(time.time())
    report=inspect(now)
    state,event=record(args.state_dir,report,now_s=now)
    # stdout lands in systemd journal, durable local operator visibility.
    if event:
        print("GLM53_INCIDENT "+json.dumps(event,sort_keys=True),flush=True)
    else:
        print("GLM53_INCIDENT_NO_CHANGE "+state["corroboration"],flush=True)
    return 0

if __name__=="__main__":
    raise SystemExit(main())
