import hashlib
import json
import subprocess
import sys
import unittest
from pathlib import Path

CLI=Path(__file__).resolve().parents[1]/"skills"/"foundry-compatibility"/"scripts"/"interop.py"

def canonical(v):
    return json.dumps(v,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")
def digest(v): return "sha256:"+hashlib.sha256(canonical(v)).hexdigest()
def envelope():
    return {"schema":"hidden-canopy.plugin-handoff.v1","producer":"elucidary","consumer":"foundry","operation":"model.preflight","correlation_id":"request-12","input":{"schema":"canopy-foundry-metadata-preflight.v1","contract":"hf_gpt2_native_v1","shape":{"architecture_contract":"hf_gpt2_native_v1"}}}

class InteropTests(unittest.TestCase):
    def run_tool(self,cmd,data=None):
        p=subprocess.run([sys.executable,str(CLI),cmd],input=data if isinstance(data,str) else json.dumps(data),text=True,capture_output=True)
        return p.returncode,json.loads(p.stdout)
    def test_capabilities(self):
        code,v=self.run_tool("capabilities")
        self.assertEqual(code,0); self.assertEqual(v["plugin"],"foundry")
        self.assertEqual(v["version"],"0.3.0")
        self.assertFalse(v["network"]); self.assertFalse(v["execution"])
        self.assertEqual({q["id"] for q in v["operations"]},{"model.preflight","evidence.export"})
    def test_receipt(self):
        e=envelope();code,v=self.run_tool("validate-handoff",e)
        self.assertEqual(code,0);self.assertEqual(v["status"],"accepted");self.assertEqual(v["code"],"METADATA_ADMITTED")
        self.assertEqual(v["input_sha256"],digest(e)); self.assertEqual(v,self.run_tool("validate-handoff",dict(reversed(list(e.items()))))[1])
        rid=v.pop("receipt_id"); self.assertEqual(rid,digest(v)); self.assertEqual(v["evidence"]["scope"],"static-model-metadata")
    def test_export_matches_receipt(self):
        e=envelope(); _,r=self.run_tool("validate-handoff",e);code,h=self.run_tool("export-evidence",e)
        self.assertEqual(code,0);self.assertEqual(h["schema"],"hidden-canopy.plugin-handoff.v1")
        self.assertEqual(h["consumer"],"dasre");self.assertEqual(h["operation"],"evidence.validate")
        self.assertEqual(h["input"]["artifact_sha256"],digest(r))
        self.assertEqual(h["input"]["artifact_bytes"],len(canonical(r)))
        self.assertEqual(h["input"]["producer_receipt_id"],r["receipt_id"])
        self.assertEqual(h["correlation_id"],e["correlation_id"])
        self.assertEqual(h["input"]["summary"],{"status":"metadata_admitted","scope":"static-model-metadata","contract_tier":"observed"})
        self.assertNotIn("shape",h["input"])
    def rejection(self,e,expected):
        for cmd in ("validate-handoff","export-evidence"):
            code,v=self.run_tool(cmd,e)
            self.assertEqual(code,2)
            self.assertEqual(v["status"],"rejected")
            self.assertEqual(v["code"],expected)
            self.assertIsNone(v["input_sha256"]);self.assertIsNone(v["evidence"])
    def test_outer_rejects(self):
        for field,value,err in [("schema","v0","UNSUPPORTED_HANDOFF_SCHEMA"),("producer","unknown","UNKNOWN_PRODUCER"),("consumer","dasre","WRONG_CONSUMER"),("operation","run","UNSUPPORTED_OPERATION"),("correlation_id","../abc","INVALID_CORRELATION_ID"),("command","secret","INVALID_HANDOFF_FIELDS")]:
            e=envelope();e[field]=value;self.rejection(e,err)
        e=envelope();del e["input"];self.rejection(e,"INVALID_HANDOFF_FIELDS")
    def test_input_rejects(self):
        e=envelope();e["input"]["shape"]["path"]="secret";self.rejection(e,"UNKNOWN_FIELD")
        e=envelope();e["input"]["shape"]["generic_moe_num_experts"]=2;self.rejection(e,"INCOMPATIBLE_MODEL_METADATA")
        for data,err in [('{"schema":1,"schema":2}',"DUPLICATE_KEY"),('{"schema":NaN}',"NONSTANDARD_JSON"),("x"*32769,"INPUT_TOO_LARGE"),("malformed","INVALID_JSON")]:
            self.rejection(data,err)
    def test_cross_fixture_vectors(self):
        examples=CLI.parents[3]/"interop"/"examples"
        e=json.loads((examples/"model-preflight.json").read_text())
        expected_r=json.loads((examples/"foundry-receipt.json").read_text())
        expected_h=json.loads((examples/"foundry-dasre-handoff.json").read_text())
        self.assertEqual(self.run_tool("validate-handoff",e),(0,expected_r))
        self.assertEqual(self.run_tool("export-evidence",e),(0,expected_h))
        for name,scope in [("dasre-metadata-receipt.json","metadata_shape_only"),("dasre-attachment-receipt.json","canonical_receipt_consistency_only")]:
            r=json.loads((examples/name).read_text())
            self.assertEqual(r["status"],"accepted")
            self.assertEqual(r["input_sha256"],digest(expected_h))
            self.assertEqual(r["evidence"]["verification_scope"],scope)
            rid=r.pop("receipt_id")
            self.assertEqual(rid,digest(r))
        rejection=json.loads((examples/"dasre-digest-rejection.json").read_text())
        self.assertEqual(rejection["code"],"ARTIFACT_DIGEST_MISMATCH")
if __name__=="__main__":unittest.main()
