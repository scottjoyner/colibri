#!/usr/bin/env python3
"""Deterministic fail-closed guards for Lenovo bounded fallback trial."""
import importlib.util
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

P=Path(__file__).resolve().parents[2]/"benchmarks/joyner-glm53-20261016/glm53_fallback_steady.py"
sp=importlib.util.spec_from_file_location("glm53_fallback_steady_test",P)
m=importlib.util.module_from_spec(sp);sys.modules[sp.name]=m;sp.loader.exec_module(m)

def point(i,tokens):
    return {"index":i,"wall_ms":100.0*(i+1),"tokens":tokens,
            "finish_reason":"length","model_matched":True}
def trial(runs=4,**kwargs):
    return m.evaluate(runs=runs,tokens=4,execute=True,
         resources=kwargs.get("resources",lambda:{"resource_ok":True}),
         pid_supplier=kwargs.get("pid_supplier",lambda:1234),
         binary_supplier=kwargs.get("binary_supplier",lambda _:m.BINARY_SHA),
         catalogue=kwargs.get("catalogue",lambda:None),
         generate=kwargs.get("generate",lambda i,*,tokens:point(i,tokens)),
         clock=kwargs.get("clock",lambda:10.0))
class FallbackSteadyTests(unittest.TestCase):
    def test_explicit_flag_required(self):
        r=m.evaluate(runs=4,tokens=4)
        self.assertEqual(r["status"],"PLAN_ONLY")
        self.assertFalse(r["dispatch_authorized"])
    def test_four_completed_still_hold(self):
        r=trial()
        self.assertEqual(r["completed_runs"],4)
        self.assertEqual(r["observed_completion_tokens"],16)
        self.assertEqual(r["p95_wall_ms"],400.0)
        self.assertEqual(r["p50_wall_ms"],250)
        self.assertEqual(r["status"],"HOLD")
        self.assertFalse(r["model_admitted"])
    def test_max_requests_bounded(self):
        with self.assertRaises(ValueError):m.evaluate(runs=17,tokens=1)
    def test_max_tokens_bounded(self):
        with self.assertRaises(ValueError):m.evaluate(runs=1,tokens=9)
    def test_non_integer_count_denied(self):
        with self.assertRaises(ValueError):m.evaluate(runs=True,tokens=1)
    def test_binary_drift_blocks_network(self):
        net=Mock(side_effect=AssertionError("network request forbidden"))
        r=trial(binary_supplier=lambda _:"b"*64,catalogue=net)
        self.assertEqual(r["reason"],"running_binary_fingerprint_changed")
        net.assert_not_called()
    def test_service_restart_stops_without_run(self):
        calls=iter([100,101])
        r=trial(pid_supplier=lambda:next(calls))
        self.assertEqual(r["reason"],"process_restarted_or_replaced")
        self.assertEqual(r["completed_runs"],0)
    def test_memory_pressure_stops_without_run(self):
        net=Mock(side_effect=AssertionError("generation forbidden"))
        r=trial(resources=lambda:{"resource_ok":False},generate=net)
        self.assertEqual(r["reason"],"ram_swap_or_psi_pressure")
        net.assert_not_called()
    def test_fail_mid_trial_records_partial(self):
        idx=iter([True,True,False,False])
        r=trial(resources=lambda:{"resource_ok":next(idx)})
        self.assertEqual(r["completed_runs"],2)
        self.assertEqual(r["reason"],"ram_swap_or_psi_pressure")
    def test_http_timeout_breaks_trial(self):
        def gen(i,*,tokens):
            if i==2:raise TimeoutError("hang")
            return point(i,tokens)
        r=trial(generate=gen)
        self.assertEqual(r["completed_runs"],2)
        self.assertEqual(r["failures"][0]["error_type"],"TimeoutError")
        self.assertEqual(r["reason"],"generation_error")
    def test_catalog_failure_prevents_generation(self):
        gen=Mock(side_effect=AssertionError("unexpected gen"))
        def bad():raise RuntimeError("missing model")
        r=trial(catalogue=bad,generate=gen)
        self.assertEqual(r["reason"],"preflight_RuntimeError")
        gen.assert_not_called()
    def test_no_weak_health_in_readiness(self):
        import ast
        text=P.read_text()
        self.assertIn('"/v1/models"',text)
        self.assertIn("binary_sha256",text)
        self.assertIn('"dispatch_authorized":False',text)
    def test_pid_mismatch(self):
        self.assertEqual(m.safe_to_continue({"resource_ok":True},expected_pid=10,current_pid=11),
                         (False,"process_restarted_or_replaced"))
    def test_request_is_nonstreaming_one_model(self):
        class Reply:
            status=200
            def __enter__(self):return self
            def __exit__(self,*args):return False
            def read(self,n):return json.dumps({"model":m.MODEL,"choices":[{"finish_reason":"length",
                "message":{"content":"OK"}}],"usage":{"completion_tokens":2}}).encode()
        class Client:
            def open(self,req,timeout):
                p=json.loads(req.data)
                assert req.full_url==m.HOST+"/v1/chat/completions"
                assert p["stream"] is False
                assert p["temperature"]==0
                assert p["model"]==m.MODEL
                assert p["max_tokens"]==8
                assert timeout==m.PER_REQUEST_SECONDS
                return Reply()
        res=m.decode(0,tokens=8,opener=Client(),clock=Mock(side_effect=[0,0.5]))
        self.assertEqual(res["tokens"],2)
    def test_unexpected_model_response_denied(self):
        class Reply:
            status=200
            def __enter__(self):return self
            def __exit__(self,*args):return False
            def read(self,n):return b'{"model":"wrong","choices":[],"usage":{"completion_tokens":2}}'
        class Client:
            def open(self,*args,**kw):return Reply()
        with self.assertRaises(RuntimeError):m.decode(0,tokens=8,opener=Client(),
                                                     clock=Mock(side_effect=[0,0.5]))
if __name__=="__main__":unittest.main()
