from __future__ import annotations

import os
import sys
import types
import unittest
import hashlib
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts.private_adapter import PrivateAdapterError, load_private_adapter
from scripts.neural_forge_worker import WorkerError, manifest_private_adapter_local_request


class PrivateAdapterTests(unittest.TestCase):
    def test_worker_independently_checks_adapter_package_binary_and_device(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            binary = root / "runner"
            package = root / "package"
            binary.write_bytes(b"approved binary")
            package.write_bytes(b"approved package")
            digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
            execution = {"backend": "cuda", "binary_name": "runner", "binary_sha256": digest(binary)}
            reference = {"package_id": "package-1", "package_sha256": digest(package),
                         "tier": "private_advanced"}
            policy = {"private_runtime": reference}
            binding = {"private_adapter_profiles": {"local-profile": {
                           "binary_ref": binary.name, "binary_sha256": digest(binary)}},
                       "private_runtimes": {"package-1": {"ref": package.name,
                           "sha256": digest(package), "binary_sha256": digest(binary)}}}
            verified_package = {**reference, "binary_sha256": digest(binary)}
            resolved = {"private_execution_kind": "adapter", "private_execution": {},
                        "execution": execution, "policy": policy, "binding": binding,
                        "private_runtime": reference, "private_runtime_package": verified_package,
                        "private_adapter_binary": binary, "device": 0}
            config = types.SimpleNamespace(binary_root=root, private_runtime_root=root, binary=None)
            adapter = types.SimpleNamespace(prepare_local_execution=lambda *args, **kwargs:
                ({}, root, root, dict(resolved)))
            arguments = dict(manifest={}, mapping={"local_profile_id": "local-profile"},
                             resource_mapping={"device": 0}, execution=execution, request={},
                             policy=policy, model_contract_id=None, adapter=adapter)
            with patch("scripts.neural_forge_worker.verified_local_binding", return_value=({}, binding)):
                manifest_private_adapter_local_request({}, config, **arguments)
                def mutate_inputs(*args, **kwargs):
                    kwargs["policy"]["private_runtime"] = None
                    kwargs["execution"]["binary_sha256"] = "0" * 64
                    return {}, root, root, {**resolved, "policy": kwargs["policy"],
                                            "execution": kwargs["execution"]}
                adapter.prepare_local_execution = mutate_inputs
                with self.assertRaises(WorkerError):
                    manifest_private_adapter_local_request({}, config, **arguments)
                self.assertEqual(policy["private_runtime"], reference)
                self.assertEqual(execution["binary_sha256"], digest(binary))
                adapter.prepare_local_execution = lambda *args, **kwargs: ({}, root, root, dict(resolved))
                for key, value in (("private_runtime", None), ("private_runtime_package", None),
                                   ("private_adapter_binary", package), ("device", 1)):
                    original = resolved[key]
                    resolved[key] = value
                    with self.subTest(key=key), self.assertRaises(WorkerError):
                        manifest_private_adapter_local_request({}, config, **arguments)
                    resolved[key] = original
                package.write_bytes(b"changed")
                with self.assertRaises(WorkerError):
                    manifest_private_adapter_local_request({}, config, **arguments)
                package.write_bytes(b"approved package")
                binary.write_bytes(b"changed")
                with self.assertRaises(WorkerError):
                    manifest_private_adapter_local_request({}, config, **arguments)

    def test_adapter_is_unavailable_without_a_local_operator_setting(self) -> None:
        with patch.dict(os.environ, {"NEURAL_FORGE_PRIVATE_ADAPTER_MODULE": ""}):
            self.assertIsNone(load_private_adapter())

    def test_adapter_module_name_fails_closed(self) -> None:
        with patch.dict(os.environ, {"NEURAL_FORGE_PRIVATE_ADAPTER_MODULE": "../operator_adapter"}):
            with self.assertRaises(PrivateAdapterError):
                load_private_adapter()

    def test_incomplete_operator_module_is_rejected(self) -> None:
        module = types.ModuleType("operator_adapter")
        with patch.dict(sys.modules, {"operator_adapter": module}), \
                patch.dict(os.environ, {"NEURAL_FORGE_PRIVATE_ADAPTER_MODULE": "operator_adapter"}):
            with self.assertRaises(PrivateAdapterError):
                load_private_adapter()


if __name__ == "__main__":
    unittest.main()
