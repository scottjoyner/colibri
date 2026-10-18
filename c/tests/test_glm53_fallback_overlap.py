#!/usr/bin/env python3
"""Synthetic concurrent prompts are not authenticated principal evidence."""
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

ROOT=Path(__file__).resolve().parents[2]/"benchmarks/joyner-glm53-20261016"
sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location("glm53_fallback_overlap_test",ROOT/"glm53_fallback_overlap.py")
m=importlib.util.module_from_spec(sp);sys.modules[sp.name]=m;sp.loader.exec_module(m)

def pair(good=True):
    return [
        {"role":"A","expected_keyword_found":good,"cross_prompt_keyword_found":False,
         "generated_tokens":1,"latency_ms":111},
        {"role":"B","expected_keyword_found":True,"cross_prompt_keyword_found":not good,
         "generated_tokens":1,"latency_ms":115},
    ]

def run(**kwargs):
    return m.evaluate(pairs=3,run=True,pid=kwargs.get("pid",lambda:99),
        binary=kwargs.get("binary",lambda _:m.BINARY_SHA),
        catalog=kwargs.get("catalog",lambda:None),
        resources=kwargs.get("resources",lambda:{"resource_ok":True}),
        pair_fn=kwargs.get("pair_fn",lambda:pair()),
        clock=lambda:1.0)

class OverlapSafetyTests(unittest.TestCase):
    def test_plan_only_without_optin(self):
        r=m.evaluate(pairs=3)
        self.assertEqual(r["status"],"PLAN_ONLY")
        self.assertFalse(r["eligible_for_dispatch"])
    def test_short_success_not_user_proof(self):
        r=run()
        self.assertEqual(r["pairs_completed"],3)
        self.assertEqual(r["reason"],"bounded_synthetic_overlap_passed_not_user_isolation")
        self.assertFalse(r["authentic_principals_verified"])
        self.assertFalse(r["failover_authorized"])
    def test_cross_label_denied(self):
        r=run(pair_fn=lambda:pair(False))
        self.assertEqual(r["reason"],"keyword_attribution_quality_failure")
        self.assertEqual(r["failed_pairs"],1)
    def test_binary_drift_denies_requests(self):
        gen=Mock(side_effect=AssertionError("network forbidden"))
        r=run(binary=lambda _:"wrong",pair_fn=gen)
        self.assertEqual(r["reason"],"running_binary_identity_changed")
        gen.assert_not_called()
    def test_resource_drift_denies_requests(self):
        gen=Mock(side_effect=AssertionError("network forbidden"))
        r=run(resources=lambda:{"resource_ok":False},pair_fn=gen)
        self.assertEqual(r["reason"],"process_or_memory_headroom_changed")
        gen.assert_not_called()
    def test_pid_drift_denies_requests(self):
        gen=Mock(side_effect=AssertionError("network forbidden"))
        pid=Mock(side_effect=[42,43])
        r=run(pid=pid,pair_fn=gen)
        self.assertEqual(r["reason"],"process_or_memory_headroom_changed")
        gen.assert_not_called()
    def test_lone_response_rejected(self):
        r=run(pair_fn=lambda:pair()[:1])
        self.assertEqual(r["reason"],"unexpected_response_attribution")
    def test_wrong_labels_rejected(self):
        def wrong():
            a=pair();a[0]["role"]="C";return a
        self.assertEqual(run(pair_fn=wrong)["reason"],"unexpected_response_attribution")
    def test_server_timeout_denied(self):
        def hang():raise TimeoutError("model timeout")
        self.assertEqual(run(pair_fn=hang)["reason"],"test_exception_TimeoutError")
    def test_bounded_count(self):
        with self.assertRaises(ValueError):m.evaluate(pairs=5,run=True)
    def test_invalid_bool_pairs(self):
        with self.assertRaises(ValueError):m.evaluate(pairs=True,run=True)
    def test_approved_labels(self):
        with self.assertRaises(ValueError):m.answer("C","GREEN")
if __name__=="__main__":unittest.main()
