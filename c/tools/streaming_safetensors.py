"""Low-RSS safetensors writer for Colibri GLM-5.3-Flash converted shards.

The original converter collects the complete 3–4 GB converted shard in RAM,
then serializes a second complete copy; this writes each tensor directly to its
final place in a temporary file. It never changes authoritative existing output.
"""
from __future__ import annotations
import gc
import json
import os
import struct
import tempfile
from pathlib import Path

import numpy as np

import convert_glm53_pinned as base

def _layout(source, group_size):
    from safetensors import safe_open
    layout = {}
    counts = {"expert":0,"f32":0,"bf16":0}
    with safe_open(source, framework="pt", device="cpu") as f:
        for key in sorted(f.keys()):
            kind = base.classify(key)
            if kind == "consumed":
                continue
            shape = list(f.get_slice(key).get_shape())
            if kind == "expert":
                if len(shape) != 2:
                    raise ValueError(f"expert not matrix: {key}")
                o,i=shape
                layout[key] = {"dtype":"U8","shape":[o*((i+1)//2)]}
                layout[key+".qs"] = {"dtype":"F32","shape":[o*((i+group_size-1)//group_size)]}
            else:
                layout[key] = {"dtype":"F32" if kind=="f32" else "BF16","shape":shape}
            counts[kind] += 1
    offset=0
    for key in sorted(layout):
        spec=layout[key]
        size={"U8":1,"F32":4,"BF16":2}[spec["dtype"]]
        for dim in spec["shape"]:
            size*=dim
        spec["data_offsets"]=[offset,offset+size]
        offset+=size
    return layout,counts,offset

def _buffer(value, dtype):
    import torch
    if dtype=="BF16":
        if not isinstance(value,torch.Tensor): raise TypeError("BF16 needs torch.Tensor")
        value=value.contiguous().view(torch.uint16).numpy()
    else:
        value=np.ascontiguousarray(value)
    return memoryview(value).cast("B")

def _write_at(fd, buf, offset):
    written=0
    while written < len(buf):
        n=os.pwrite(fd,buf[written:],offset+written)
        if n<=0:
            raise OSError("zero-byte pwrite")
        written+=n

def convert_shard(source, out_path, group_size=64):
    from safetensors import safe_open
    output=Path(out_path)
    if output.exists():
        raise FileExistsError(f"refuse overwrite of existing output: {output}")
    layout,stats,payload_bytes=_layout(source,group_size)
    header={"__metadata__":{"format":"pt"}}
    for key in sorted(layout):
        header[key]=layout[key]
    encoded=json.dumps(header,separators=(",",":"),ensure_ascii=False).encode()
    encoded+=b" "*((-len(encoded))%8)
    header_prefix=struct.pack("<Q",len(encoded))+encoded
    data_start=len(header_prefix)
    fd,path=tempfile.mkstemp(prefix=".colibri-incomplete-",suffix=".safetensors",dir=output.parent)
    valid=False
    try:
        os.ftruncate(fd,data_start+payload_bytes)
        _write_at(fd,memoryview(header_prefix),0)
        with safe_open(source,framework="pt",device="cpu") as f:
            keys=set(f.keys())
            for idx,key in enumerate(sorted(keys)):
                kind=base.classify(key)
                if kind=="consumed":
                    continue
                w=base.dequant(f,key,keys)
                if kind=="expert":
                    if w.ndim!=2:
                        raise ValueError(f"expert not 2D: {key}")
                    q,s=base.quant_int4_grouped(w,group_size)
                    values=[(key,q,"U8"),(key+".qs",s,"F32")]
                elif kind=="f32":
                    values=[(key,np.ascontiguousarray(w),"F32")]
                else:
                    values=[(key,base.to_bf16(w),"BF16")]
                for name,value,dtype in values:
                    buf=_buffer(value,dtype)
                    start,end=layout[name]["data_offsets"]
                    if len(buf)!=end-start:
                        raise ValueError(f"converted size mismatch {name}: {len(buf)} != {end-start}")
                    _write_at(fd,buf,data_start+start)
                    del buf
                del values,w
                if idx%16==0: gc.collect()
        os.fsync(fd)
        os.close(fd);fd=-1
        # This verifies the final container can be parsed before it is made authoritative.
        with safe_open(path,framework="pt",device="cpu") as verify:
            keys=verify.keys()
            if len(keys)!=len(layout) or set(keys)!=set(layout):
                raise ValueError("written safetensors keys mismatch")
            for name in keys:
                item=verify.get_slice(name)
                expected=layout[name]
                if item.get_dtype()!=expected["dtype"] or list(item.get_shape())!=expected["shape"]:
                    raise ValueError(f"written tensor metadata mismatch: {name}")
        os.replace(path,output)
        valid=True
    finally:
        if fd>=0: os.close(fd)
        if not valid and os.path.exists(path): os.unlink(path)
    return stats
