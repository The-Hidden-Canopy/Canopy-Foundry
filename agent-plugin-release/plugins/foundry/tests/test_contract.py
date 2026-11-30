import json
import subprocess
import sys
import unittest
from pathlib import Path

CLI = Path(__file__).resolve().parents[1] / "skills" / "foundry-compatibility" / "scripts" / "check_contract.py"

class Tests(unittest.TestCase):
    def run_check(self, contract, shape):
        p = subprocess.run([sys.executable, str(CLI), "check", contract], input=shape, text=True, capture_output=True)
        return p.returncode, json.loads(p.stdout)
    def test_catalog(self):
        p = subprocess.run([sys.executable, str(CLI), "catalog"], text=True, capture_output=True, check=True)
        c = json.loads(p.stdout)
        self.assertFalse(c["catalog"]["profiles"]["cpu-smoke"]["enabled"])
        self.assertFalse(c["catalog"]["profiles"]["opencl-smoke"]["enabled"])
    def test_dense(self):
        code, result = self.run_check("hf_gpt2_native_v1", '{"architecture_contract":"hf_gpt2_native_v1"}')
        self.assertEqual(code, 0)
        self.assertTrue(result["admitted"])
        self.assertEqual(result["tier"], "observed")
    def test_experimental(self):
        code, result = self.run_check("generic_moe_native_v1", '{}')
        self.assertEqual(code, 0)
        self.assertEqual(result["tier"], "experimental")
    def test_rejections(self):
        for shape in ('{"architecture_contract":"ida_lattice_native_v1"}','{"generic_moe_num_experts":2}', '{"private_path":"C:/secret"}', '{"generic_moe_num_experts":true}', '{"generic_moe_num_experts":1,"generic_moe_num_experts":2}', '{"generic_moe_num_experts":NaN}', '[]', 'x'*17000):
            code,result = self.run_check("hf_gpt2_native_v1", shape)
            self.assertEqual(code, 2)
            self.assertFalse(result["admitted"])
        code,result = self.run_check("generic_moe_native_v1", '{"generic_moe_shared_expert_width":16}')
        self.assertEqual(code, 2)
        self.assertFalse(result["admitted"])
    def test_manifest_identity(self):
        root = CLI.parents[3]
        portable=json.loads((root/"plugin.json").read_text())
        claude=json.loads((root/".claude-plugin"/"plugin.json").read_text())
        for key in ("name","description","version","license"):
            self.assertEqual(portable[key],claude[key])
        self.assertTrue((root/"LICENSE").is_file())

if __name__ == "__main__": unittest.main()
