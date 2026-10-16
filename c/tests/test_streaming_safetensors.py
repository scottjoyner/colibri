"""Golden output equivalence and fail-closed memory-saving writer tests."""
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from safetensors import safe_open

TOOLS=Path(__file__).resolve().parents[1]/"tools"
sys.path.insert(0,str(TOOLS))
import convert_glm53_pinned as base
import streaming_safetensors as stream

class StreamingConverterTest(unittest.TestCase):
    def make_source(self,root, use_fp8=False):
        data={
            "model.language_model.layers.1.mlp.experts.0.gate_proj.weight":torch.arange(384,dtype=torch.float32).reshape(3,128)/199,
            "model.language_model.layers.1.mlp.experts.0.down_proj.weight":torch.arange(512,dtype=torch.float32).reshape(4,128)/103,
            "model.language_model.embed_tokens.weight":torch.arange(512,dtype=torch.float32).reshape(4,128)/13,
            "model.language_model.layers.1.self_attn.dt_bias":torch.arange(128,dtype=torch.float32)/193,
        }
        if use_fp8:
            key="model.language_model.layers.1.mlp.experts.0.gate_proj.weight"
            data[key]=data[key].to(torch.float8_e4m3fn)
            data[key+"_scale_inv"]=torch.ones((1,1),dtype=torch.float32)*0.75
        path=root/"input.safetensors"
        save_file(data,str(path))
        return path

    def compare(self,fp8=False):
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory);src=self.make_source(d,fp8);before=hashlib.sha256(src.read_bytes()).hexdigest()
            normal=d/"reference.safetensors"
            lower=d/"stream.safetensors"
            expect=base.convert_shard(str(src),str(normal),64)
            actual=stream.convert_shard(str(src),str(lower),64)
            self.assertEqual(expect,actual)
            with safe_open(str(normal),framework="pt",device="cpu") as a, \
                 safe_open(str(lower),framework="pt",device="cpu") as b:
                self.assertEqual(set(a.keys()),set(b.keys()))
                self.assertEqual(a.metadata(),b.metadata())
                for k in a.keys():
                    self.assertTrue(torch.equal(a.get_tensor(k),b.get_tensor(k)),k)
                    self.assertEqual(a.get_slice(k).get_dtype(),b.get_slice(k).get_dtype())
            self.assertEqual(hashlib.sha256(src.read_bytes()).hexdigest(),before)
            self.assertGreater(lower.stat().st_size,1000)
            return lower

    def test_float_tensor_numerical_equivalence(self):
        self.compare()
    def test_fp8_scale_dequant_numerical_equivalence(self):
        self.compare(True)
    def test_refuses_authoritative_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory);src=self.make_source(d)
            target=d/"persist.safetensors";target.write_bytes(b"original")
            with self.assertRaises(FileExistsError):
                stream.convert_shard(str(src),str(target))
            self.assertEqual(target.read_bytes(),b"original")
    def test_invalid_source_does_not_publish_output(self):
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory);src=d/"bad.safetensors";src.write_bytes(b"not valid")
            target=d/"out.safetensors"
            with self.assertRaises(Exception):
                stream.convert_shard(str(src),str(target))
            self.assertFalse(target.exists())
    def test_source_does_not_change_on_error(self):
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory);src=d/"bad.safetensors";src.write_bytes(b"not valid")
            before=src.read_bytes()
            with self.assertRaises(Exception):
                stream.convert_shard(str(src),str(d/"out.safetensors"))
            self.assertEqual(src.read_bytes(),before)

if __name__=="__main__":
    unittest.main()
