"""Fail-closed tests for locally pinned public GLM-5.3-Flash conversion."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CONVERTER = Path(__file__).resolve().parents[1] / "tools" / "convert_glm53_pinned.py"
SHA = "46a050bec13002ad29ee795c16e61cf4fa3c4a9c"
OTHER = "0" * 40

class PinnedConversionGates(unittest.TestCase):
    def invoke(self, *args):
        return subprocess.run([sys.executable, str(CONVERTER), *map(str, args)],
                              capture_output=True, text=True, timeout=15)
    def test_requires_revision(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.invoke("--indir",d,"--outdir",str(Path(d)/"out"))
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("--revision",r.stderr)
    def test_rejects_partial_hash(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d)/"out"
            r = self.invoke("--revision","main","--indir",d,"--outdir",target)
            self.assertNotEqual(r.returncode, 0)
            self.assertFalse(target.exists())
    def test_preserves_preexisting_unknown_data(self):
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/"source"; src.mkdir()
            dst=Path(d)/"out"; dst.mkdir()
            witness=dst/"keep.txt"; witness.write_text("preserve")
            r=self.invoke("--revision",SHA,"--indir",src,"--outdir",dst)
            self.assertNotEqual(r.returncode,0)
            self.assertEqual(witness.read_text(),"preserve")
    def test_rejects_mixed_provenance(self):
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/"source"; src.mkdir()
            dst=Path(d)/"out"; dst.mkdir()
            (dst/".source-revision.json").write_text(json.dumps({"repo":"zai-org/GLM-5.3-Flash","revision":OTHER}))
            r=self.invoke("--revision",SHA,"--indir",src,"--outdir",dst)
            self.assertNotEqual(r.returncode,0)
            self.assertIn("source revision mismatch",r.stderr)
    def test_licenses_fresh_empty_directory_only(self):
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/"source"; src.mkdir()
            dst=Path(d)/"out"
            r=self.invoke("--revision",SHA,"--indir",src,"--outdir",dst)
            self.assertEqual(r.returncode,0,r.stderr)
            self.assertEqual(json.loads((dst/".source-revision.json").read_text()),{"repo":"zai-org/GLM-5.3-Flash","revision":SHA})
            self.assertFalse(list(dst.glob("*.safetensors")))
    def test_missing_completed_digest_refuses_resume(self):
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/"source";src.mkdir()
            dst=Path(d)/"out";dst.mkdir()
            (dst/".source-revision.json").write_text(json.dumps({"repo":"zai-org/GLM-5.3-Flash","revision":SHA}))
            (dst/".converted.json").write_text(json.dumps(["fake.safetensors"]))
            (dst/"fake.safetensors").write_bytes(b"not-verified")
            r=self.invoke("--revision",SHA,"--indir",src,"--outdir",dst)
            self.assertNotEqual(r.returncode,0)
            self.assertIn("manifest and completed-list disagree",r.stderr)
    def test_modified_completed_shard_refuses_resume(self):
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/"source";src.mkdir()
            dst=Path(d)/"out";dst.mkdir()
            (dst/".source-revision.json").write_text(json.dumps({"repo":"zai-org/GLM-5.3-Flash","revision":SHA}))
            (dst/".converted.json").write_text(json.dumps(["fake.safetensors"]))
            (dst/".converted-sha256.json").write_text(json.dumps({"fake.safetensors":"0"*64}))
            (dst/"fake.safetensors").write_bytes(b"changed")
            r=self.invoke("--revision",SHA,"--indir",src,"--outdir",dst)
            self.assertNotEqual(r.returncode,0)
            self.assertIn("custody mismatch",r.stderr)
    def test_atomic_json_roundtrip(self):
        import importlib.util
        spec=importlib.util.spec_from_file_location("converter",CONVERTER)
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"manifest.json"
            mod.atomic_json(str(p),{"rev":SHA})
            self.assertEqual(json.loads(p.read_text()),{"rev":SHA})
            self.assertEqual([f.name for f in Path(d).iterdir()],["manifest.json"])

if __name__=="__main__":
    unittest.main()
