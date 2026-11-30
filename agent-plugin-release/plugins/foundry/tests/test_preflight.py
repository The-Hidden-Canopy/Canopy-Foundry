import json
import subprocess
import sys
import unittest
import hashlib
from pathlib import Path
CLI=Path(__file__).resolve().parents[1]/"skills"/"foundry-compatibility"/"scripts"/"preflight.py"

def envelope():
    return {"schema":"canopy-foundry-metadata-preflight.v1","contract":"hf_gpt2_native_v1","shape":{"architecture_contract":"hf_gpt2_native_v1"},"profile":{"id":"cuda-local","precision":"legacy_bf16","optimizer":"lion","attention":"scalar_flash"},"format":{"mode":"base_model","architecture_contract":"hf_gpt2_native_v1","header_format":"hf_gpt2_native_v1","weights_file":"model.safetensors","weights_dtype":"BF16","orientation":"native_row_major","model_file_present":True,"manifest_file_present":True}}

class Tests(unittest.TestCase):
    def run_check(self, data=None, command="preflight"):
        p=subprocess.run([sys.executable,str(CLI),command],input=json.dumps(data) if not isinstance(data,str) else data,text=True,capture_output=True)
        return p.returncode,json.loads(p.stdout)
    def test_schema(self):
        code,r=self.run_check(command="schema")
        self.assertEqual(code,0)
        self.assertFalse(r["additionalProperties"])
    def test_catalog(self):
        code,r=self.run_check(command="catalog")
        self.assertEqual(code,0)
        self.assertFalse(r["evidence"]["catalog"]["profiles"]["cpu-smoke"]["enabled"])
    def test_admitted_receipt(self):
        p=envelope()
        code,r=self.run_check(p)
        self.assertEqual(code,0)
        self.assertEqual(r["status"],"metadata_admitted")
        self.assertEqual(r,self.run_check(dict(reversed(list(p.items()))))[1])
        rid=r.pop("receipt_id")
        self.assertEqual(rid,hashlib.sha256(json.dumps(r,sort_keys=True,separators=(",",":"),ensure_ascii=True).encode("ascii")).hexdigest())
        self.assertNotIn("format",r["limitation"])
    def reject(self,p,expected):
        code,r=self.run_check(p)
        self.assertEqual(code,2)
        self.assertEqual(r["code"],expected)
        self.assertNotIn("input_sha256",r)
        self.assertNotIn("evidence",r)
    def test_profile(self):
        for field,value,code in [("id","cpu-smoke","profile_disabled"),("id","missing","unknown_profile"),("precision","fp16","precision_not_declared"),("optimizer","adamw","optimizer_not_declared"),("attention","other","attention_not_declared")]:
            p=envelope();p["profile"][field]=value;self.reject(p,code)
    def test_format(self):
        for field,value,code in [("header_format","ida_lattice_native_v1","format_contract_mismatch"),("weights_file","../model.safetensors","weights_filename_not_native"),("weights_dtype","FP32","format_not_native"),("model_file_present",False,"declared_artifact_missing"),("manifest_file_present",1,"invalid_boolean_metadata"),("mode","other","invalid_format_mode")]:
            p=envelope();p["format"][field]=value;self.reject(p,code)
        p=envelope();p["format"]["mode"]="resume";self.reject(p,"declared_optimizer_missing")
        p["format"]["optimizer_file_present"]=True;self.reject(p,"resumability_not_declared")
        p["format"]["checkpoint_resumable"]=True;self.assertEqual(self.run_check(p)[0],0)
    def test_unsupported(self):
        p=envelope();p["shape"]["generic_moe_num_experts"]=3;self.reject(p,"incompatible_model_metadata")
        p=envelope();p["contract"]="private";self.reject(p,"unsupported_contract")
        p=envelope();p["shape"]["generic_moe_top_k"]=True;self.reject(p,"invalid_numeric_metadata")
        p=envelope();p["shape"]["token"]="SECRET";self.reject(p,"unknown_field")
        p=envelope();p["schema"]="old";self.reject(p,"unsupported_schema")
        p=envelope();del p["shape"];self.reject(p,"missing_field")
    def test_bad_json(self):
        for data,code in [("x"*33000,"input_too_large"),('{"schema":0,"schema":1}',"duplicate_key"),('{"schema":NaN}',"nonstandard_json"),("wrong","invalid_json"),("[]","invalid_object")]:
            self.reject(data,code)
if __name__=="__main__": unittest.main()
