#!/usr/bin/env python3
"""Fail-closed incident journaling cannot become routing/loaded-model authority."""
from pathlib import Path
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]/"benchmarks/joyner-glm53-20261016"
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location("glm53_incident_coordinator_test",ROOT/"glm53_incident_coordinator.py")
c=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=c;spec.loader.exec_module(c)
NOW=1792342000
FAILURE="JOYNER_UNREACHABLE_BOTH_NETWORK_PATHS"
NO_QUORUM="NO_QUORUM"

def physical_payload(epoch=NOW-9,*,state="UNREACHABLE",alarm="REMOTE_UNREACHABLE"):
    return json.dumps({"schema":1,"last_epoch_s":epoch,
        "remote_state":state,"alarm":alarm,"consecutive_failures":5,
        "decision":"HOLD","eligible_for_dispatch":False,
        "failover_authorized":False,"model_loaded_proven":False}).encode()

def report(code=FAILURE):
    return {"corroboration":code,"decision":"HOLD","failover_authorized":False,
            "witnesses":[{"host":"x1-370"},{"host":"xwing"}],
            "errors":[]}
class CoordinatorTests(unittest.TestCase):
    def test_realistic_two_paths_correlate(self):
        data=c.classify(now_s=NOW,local_payload=physical_payload(),
                        peer_payload=physical_payload())
        self.assertEqual(data["corroboration"],FAILURE)
        self.assertFalse(data["failover_authorized"])
    def test_one_missing_observer_no_quorum(self):
        data=c.classify(now_s=NOW,local_payload=physical_payload(),peer_payload=None)
        self.assertEqual(data["corroboration"],NO_QUORUM)
        self.assertEqual(data["errors"],["xwing"])
    def test_stale_observer_no_quorum(self):
        data=c.classify(now_s=NOW,local_payload=physical_payload(),
                        peer_payload=physical_payload(epoch=NOW-500))
        self.assertEqual(data["corroboration"],NO_QUORUM)
    def test_first_observation_escalates(self):
        state,event=c.transition(None,report(),now_s=NOW)
        self.assertEqual(event["event_type"],"transition")
        self.assertEqual(event["decision"],"HOLD")
        self.assertFalse(state["eligible_for_dispatch"])
    def test_repeat_is_deduplicated(self):
        first,_=c.transition(None,report(),now_s=NOW)
        second,event=c.transition(first,report(),now_s=NOW+50)
        self.assertIsNone(event)
        self.assertEqual(second["last_event_epoch_s"],NOW)
    def test_hourly_reaffirmation(self):
        first,_=c.transition(None,report(),now_s=NOW)
        _,event=c.transition(first,report(),now_s=NOW+3601)
        self.assertEqual(event["event_type"],"heartbeat")
    def test_no_quorum_transition_escalates(self):
        first,_=c.transition(None,report(),now_s=NOW)
        state,event=c.transition(first,report(NO_QUORUM),now_s=NOW+1)
        self.assertEqual(event["corroboration"],NO_QUORUM)
        self.assertEqual(state["transitions"],2)
        self.assertFalse(state["failover_authorized"])
    def test_fake_admitted_authority_denied(self):
        invalid=report()
        invalid["failover_authorized"]=True
        with self.assertRaises(ValueError):c.transition(None,invalid,now_s=NOW)
    def test_corrupted_state_denied(self):
        state,_=c.transition(None,report(),now_s=NOW)
        state["last_event_epoch_s"]=NOW+100
        with self.assertRaises(ValueError):c.transition(state,report(),now_s=NOW+50)
    def test_repeated_timestamp_rejected(self):
        state,_=c.transition(None,report(),now_s=NOW)
        with self.assertRaises(ValueError):c.transition(state,report(),now_s=NOW)
    def test_persistent_deduplicated_journal(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td)/"state"
            c.record(d,report(),now_s=NOW)
            c.record(d,report(),now_s=NOW+50)
            c.record(d,report(NO_QUORUM),now_s=NOW+60)
            entries=[json.loads(x) for x in (d/"incidents.jsonl").read_text().splitlines()]
            self.assertEqual(len(entries),2)
            self.assertEqual(entries[1]["corroboration"],NO_QUORUM)
            self.assertEqual((d/"incidents.jsonl").stat().st_mode&0o777,0o600)
            self.assertEqual(json.loads((d/"state.json").read_text())["transitions"],2)
    def test_unsafe_journal_symlink_denied(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td)/"state";d.mkdir(mode=0o700)
            innocent=Path(td)/"innocent";innocent.write_text("keep")
            (d/"incidents.jsonl").symlink_to(innocent)
            with self.assertRaises(ValueError):c.record(d,report(),now_s=NOW)
            self.assertEqual(innocent.read_text(),"keep")
    def test_invalid_journal_mode_denied(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td)/"state";d.mkdir(mode=0o700)
            j=d/"incidents.jsonl";j.write_text("");j.chmod(0o644)
            with self.assertRaises(ValueError):c.record(d,report(),now_s=NOW)
    def test_limit_prevents_overwriting_ledger(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td)/"state"
            with patch.object(c,"MAX_JOURNAL",1):
                with self.assertRaises(ValueError):c.record(d,report(),now_s=NOW)
            self.assertFalse((d/"state.json").exists())
    def test_failed_state_write_preserves_prior_state(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td)/"state"
            c.record(d,report(),now_s=NOW)
            prior=(d/"state.json").read_bytes()
            with patch.object(c,"_atomic_state",side_effect=OSError("disk error")):
                with self.assertRaises(OSError):
                    c.record(d,report(NO_QUORUM),now_s=NOW+1)
            self.assertEqual(prior,(d/"state.json").read_bytes())
    def test_remote_witness_timeout_means_no_quorum(self):
        import subprocess
        with patch.object(c,"read_local",return_value=physical_payload()),patch.object(
            c,"read_xwing",side_effect=subprocess.TimeoutExpired("ssh",7)
        ):
            self.assertEqual(c.inspect(NOW)["corroboration"],NO_QUORUM)
    def test_invalid_host_model_identity_never_claims_proof(self):
        local=json.loads(physical_payload())
        local["model_loaded_proven"]=True
        out=c.classify(now_s=NOW,local_payload=json.dumps(local).encode(),
                       peer_payload=physical_payload())
        self.assertEqual(out["corroboration"],NO_QUORUM)
    def test_clock_skew_means_no_quorum(self):
        out=c.classify(now_s=NOW,local_payload=physical_payload(NOW-4),
                       peer_payload=physical_payload(NOW-150))
        self.assertEqual(out["corroboration"],NO_QUORUM)
if __name__=="__main__":unittest.main()
