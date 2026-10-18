#!/usr/bin/env python3
"""No router authority can arise from a locally generated model token."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

PATH=Path(__file__).resolve().parents[2]/"benchmarks/joyner-glm53-20261016/glm53_fallback_qualify.py"
sp=importlib.util.spec_from_file_location("glm53_fallback_qualify_test",PATH)
f=importlib.util.module_from_spec(sp);sys.modules[sp.name]=f;sp.loader.exec_module(f)

MEM="MemAvailable: 8321904 kB\nSwapFree: 3145728 kB\n"
PRESSURE="some avg10=0.00 avg60=0.00 total=4\nfull avg10=0.00 avg60=0.00 total=0\n"

def resources(ok=True):
    return {"resource_ok":ok,"ram_kib":8000000,"swap_free_kib":3100000,
            "full_psi_avg10":0.0}
def source(url,*,data=None):
    if url.endswith("/health"):
        return {"status":"ok"}
    if url.endswith("/v1/models"):
        return {"data":[{"id":"lenovo-lfm-cpu"}]}
    if url.endswith("/v1/chat/completions"):
        assert data is not None
        body=json.loads(data)
        assert body["model"]=="lenovo-lfm-cpu"
        assert body["max_tokens"]==1
        assert body["stream"] is False
        return {"model":"lenovo-lfm-cpu","choices":[{"finish_reason":"length",
                "message":{"content":"O"}}],"usage":{"completion_tokens":1}}
    raise AssertionError("no arbitrary URL")
def qualification(execute=False,*,service=None,fetch=None,resource=None,profile="lenovo-lfm-cpu"):
    return f.qualify(profile,execute=execute,
              resources=resource or (lambda:resources()),
              service_active=service or (lambda _:True),
              fetch=fetch or source,clock=Mock(side_effect=[1.0,1.14]) if execute else Mock())

class FallbackQualificationTests(unittest.TestCase):
    def test_good_preflight_still_hold(self):
        r=qualification()
        self.assertEqual(r["reason"],"generation_not_requested")
        self.assertTrue(r["model_catalog_listed"])
        self.assertFalse(r["eligible_for_dispatch"])
    def test_good_one_token_not_admission(self):
        r=qualification(True)
        self.assertTrue(r["one_token_generated"])
        self.assertEqual(r["wall_ms"],140)
        self.assertFalse(r["owner_bound_execution_verified"])
        self.assertFalse(r["admission_verified"])
        self.assertFalse(r["model_compatible_with_glm53"])
        self.assertFalse(r["failover_authorized"])
        self.assertEqual(r["decision"],"HOLD")
    def test_swap_floor_denied(self):
        mem="MemAvailable: 8000000 kB\nSwapFree: 1 kB\n"
        self.assertFalse(f.ram_state(mem,PRESSURE)["resource_ok"])
    def test_ram_floor_denied(self):
        mem="MemAvailable: 100000 kB\nSwapFree: 3000000 kB\n"
        self.assertFalse(f.ram_state(mem,PRESSURE)["resource_ok"])
    def test_pressure_denied(self):
        psi="some avg10=0.00\nfull avg10=0.03 avg60=0.00 total=9\n"
        self.assertFalse(f.ram_state(MEM,psi)["resource_ok"])
    def test_missing_psi_denied(self):
        with self.assertRaises(ValueError):f.ram_state(MEM,"some avg10=0.0")
    def test_inf_psi_denied(self):
        with self.assertRaises(ValueError):
            f.ram_state(MEM,"full avg10=nan avg60=0.00 total=9")
    def test_unknown_profile_denied(self):
        with self.assertRaises(ValueError):
            qualification(profile="http://othernode.invalid")
    def test_resource_denied_before_network(self):
        net=Mock(side_effect=AssertionError("shouldn't touch endpoint"))
        r=qualification(True,resource=lambda:resources(False),fetch=net)
        self.assertEqual(r["reason"],"insufficient_ram_swap_or_psi_headroom")
        net.assert_not_called()
    def test_inactive_user_service_denied(self):
        net=Mock(side_effect=AssertionError("no GET expected"))
        r=qualification(True,service=lambda _:False,fetch=net)
        self.assertEqual(r["reason"],"pinned_user_service_not_active")
        net.assert_not_called()
    def test_catalog_mismatch_denied(self):
        def bad(url,*,data=None):
            if url.endswith("/v1/models"):return {"data":[{"id":"unknown"}]}
            return source(url,data=data)
        r=qualification(True,fetch=bad)
        self.assertEqual(r["reason"],"model_catalog_absent_or_mismatch")
    def test_failed_health_denied(self):
        def bad(url,*,data=None):
            if url.endswith("/health"):return {"healthy":False,"status":"ok"}
            return source(url,data=data)
        r=qualification(True,fetch=bad)
        self.assertEqual(r["reason"],"health_explicitly_unhealthy")
    def test_ambiguous_health_denied(self):
        def bad(url,*,data=None):
            if url.endswith("/health"):return {}
            return source(url,data=data)
        self.assertEqual(qualification(True,fetch=bad)["reason"],"health_explicitly_unhealthy")
    def test_completion_wrong_model_denied(self):
        def bad(url,*,data=None):
            if url.endswith("/v1/chat/completions"):
                return {"model":"wrong","choices":[{"finish_reason":"stop",
                    "message":{"content":"OK"}}],"usage":{"completion_tokens":1}}
            return source(url,data=data)
        self.assertEqual(qualification(True,fetch=bad)["reason"],
                         "incomplete_or_mismatched_generation")
    def test_completion_without_usage_denied(self):
        def bad(url,*,data=None):
            if url.endswith("/v1/chat/completions"):
                return {"model":"lenovo-lfm-cpu","choices":[{"finish_reason":"stop",
                    "message":{"content":"OK"}}]}
            return source(url,data=data)
        self.assertEqual(qualification(True,fetch=bad)["reason"],
                         "incomplete_or_mismatched_generation")
    def test_empty_completion_denied(self):
        def bad(url,*,data=None):
            if url.endswith("/v1/chat/completions"):
                return {"model":"lenovo-lfm-cpu","choices":[{"finish_reason":"stop",
                    "message":{"content":""}}],"usage":{"completion_tokens":1}}
            return source(url,data=data)
        self.assertEqual(qualification(True,fetch=bad)["reason"],
                         "incomplete_or_mismatched_generation")
    def test_network_error_fail_closed(self):
        def bad(*args,**kwargs):raise TimeoutError("route failure")
        self.assertEqual(qualification(True,fetch=bad)["reason"],"probe_failure_TimeoutError")
    def test_no_redirects_supported(self):
        self.assertIsInstance(f.OPENER.handlers[0],object)
        self.assertIsNone(f.NoRedirect().redirect_request(None,None,302,None,None,"http://bad"))
if __name__=="__main__":unittest.main()
