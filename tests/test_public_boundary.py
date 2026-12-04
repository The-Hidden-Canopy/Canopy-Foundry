from __future__ import annotations

import json
import sys
import subprocess
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from check_public_boundary import (  # noqa: E402
    BoundaryScanError, _git_history_blobs, _gitlinks, _nested_git_metadata, check_boundary,
)


class PublicBoundaryTests(unittest.TestCase):
    def test_exact_submission_archive_admission(self) -> None:
        import hashlib
        import io
        import zipfile
        from check_public_boundary import _approved_archive_findings
        path = "plugin-candidates/fixture.zip"
        target = io.BytesIO()
        with zipfile.ZipFile(target, "w") as archive:
            for index in range(30):
                archive.writestr(f"docs/item-{index}.md", "public fixture")
        blob = target.getvalue()
        with patch("check_public_boundary._APPROVED_SUBMISSION_ARCHIVES",
                   {path: hashlib.sha256(blob).hexdigest()}):
            self.assertEqual(_approved_archive_findings(path, blob), [])
            self.assertIsNone(_approved_archive_findings(path, blob + b"x"))
            self.assertIsNone(_approved_archive_findings("other.zip", blob))

    def test_history_scan_fails_closed_for_incomplete_and_binary_content(self) -> None:
        with patch("check_public_boundary._git_history_paths", side_effect=BoundaryScanError("unavailable")):
            self.assertTrue(any("history scan incomplete" in item for item in check_boundary(ROOT, include_history=True)))
        with patch("check_public_boundary._git_history_paths", return_value=[]), \
                patch("check_public_boundary._git_history_blobs", return_value=[("a" * 40, "opaque.bin", b"\x00")]):
            self.assertTrue(any("cannot be inspected as text" in item for item in check_boundary(ROOT, include_history=True)))

    def test_history_blob_errors_and_large_objects_fail_closed(self) -> None:
        object_id = "a" * 40
        enumerated = subprocess.CompletedProcess([], 0, f"{object_id} sample.txt\n".encode(), b"")
        failed = subprocess.CompletedProcess([], 1, b"", b"")
        oversized = subprocess.CompletedProcess([], 0, f"{object_id} blob 8388609\n".encode(), b"")
        truncated = subprocess.CompletedProcess([], 0, f"{object_id} blob 10\n".encode(), b"")
        for results in ([failed], [enumerated, failed], [enumerated, oversized],
                        [enumerated, truncated, subprocess.CompletedProcess([], 0, b"short", b"")]):
            with self.subTest(results=results), patch("check_public_boundary.subprocess.run", side_effect=results):
                with self.assertRaises(BoundaryScanError):
                    _git_history_blobs(ROOT)

    def test_nested_git_file_is_detected_and_root_file_is_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / ".git").write_text("gitdir: elsewhere\n")
            (root / "nested").mkdir()
            (root / "nested" / ".git").write_text("gitdir: elsewhere\n")
            self.assertEqual(_nested_git_metadata(root), ["nested/.git"])

    def test_gitlink_is_reported_and_clean_blob_is_inspected(self) -> None:
        oid = "a" * 40
        index = subprocess.CompletedProcess([], 0, f"160000 {oid} 0\tnested\0".encode(), b"")
        with patch("check_public_boundary.subprocess.run", return_value=index):
            self.assertEqual(_gitlinks(ROOT), ["nested"])
        calls = [subprocess.CompletedProcess([], 0, f"{oid} file.txt\n".encode(), b""),
                 subprocess.CompletedProcess([], 0, f"{oid} blob 5\n".encode(), b""),
                 subprocess.CompletedProcess([], 0, b"clean", b"")]
        with patch("check_public_boundary.subprocess.run", side_effect=calls):
            self.assertEqual(_git_history_blobs(ROOT), [(oid, "file.txt", b"clean")])

    def test_public_boundary_is_clean(self) -> None:
        self.assertEqual(check_boundary(ROOT), [])

    def test_nested_repository_is_not_present(self) -> None:
        self.assertFalse((ROOT / "neural-foundry" / ".git").exists())

    def test_public_catalog_optimizer_policy(self) -> None:
        catalog = json.loads(
            (ROOT / "configs" / "public" / "capabilities.json").read_text(encoding="utf-8")
        )
        self.assertTrue(catalog["profiles"])
        self.assertEqual(
            set(catalog["profiles"]),
            {"cuda-local", "opencl-smoke", "cpu-smoke"},
        )
        self.assertNotIn("edge-full", catalog["profiles"])
        self.assertNotIn("edge-swift", catalog["profiles"])
        self.assertNotIn("ai", catalog["profiles"])
        self.assertNotIn("moe", catalog["profiles"])
        for profile_id, profile in catalog["profiles"].items():
            expected = [] if profile_id in {"opencl-smoke", "cpu-smoke"} else ["lion"]
            self.assertEqual(profile["supported_optimizers"], expected)
            self.assertFalse(set(profile) & {"model", "training", "input", "dataset", "checkpoint"})

    def test_public_worker_has_no_legacy_private_contract_symbols(self) -> None:
        legacy_schema = "ida-" + "native-execution-request.v1"
        for relative in (
            "scripts/compatibility.py",
            "scripts/deployment_map.py",
            "scripts/neural_forge_worker.py",
        ):
            text = (ROOT / relative).read_text(encoding="utf-8")
            with self.subTest(relative=relative):
                self.assertNotIn(legacy_schema, text)
                self.assertNotIn("validate_v3_native_execution_request", text)
                self.assertNotIn("project_v3_native_execution_request", text)

    def test_cli_welcome_explains_the_local_power_path(self) -> None:
        welcome = (ROOT / "include" / "ida_native" / "cli_welcome.hpp").read_text(encoding="utf-8")
        self.assertIn("Power path: local config -> local data/checkpoint -> native trainer.", welcome)
        self.assertIn("Control path:", welcome)
        self.assertIn("docs/hf-git-cache.md", welcome)
        self.assertIn("Kernel telemetry: disabled by default", welcome)
        self.assertIn("--kernel-telemetry DIR", welcome)
        self.assertIn("credentials", welcome)
        self.assertIn("promotion claims stay local.", welcome)
        self.assertNotIn("worker-token", welcome.lower())

    def test_kernel_telemetry_contract_is_local_and_bounded(self) -> None:
        source = (ROOT / "src" / "telemetry.cpp").read_text(encoding="utf-8")
        ontology = (ROOT / "include-public" / "ida_native" / "ontology.hpp").read_text(encoding="utf-8")
        self.assertIn('"native-kernel-telemetry.v2"', source)
        self.assertIn("native_ontology_v2", ontology)
        self.assertIn("host_enqueue_only", ontology)
        self.assertIn("device_execution_timing", ontology)
        self.assertIn('"coverage_scope", "wrapped_public_launch_sites_only"', source)
        self.assertIn("kMaxTelemetryBytes", ontology)
        self.assertIn("kMaxTelemetryRecords", ontology)
        self.assertIn("telemetry_overflowed", ontology)
        self.assertIn("std::fwrite", ontology)
        self.assertIn("std::fputc", ontology)
        self.assertIn("telemetry exceeded the bounded public export limit", source)
        self.assertIn("output.flush()", source)
        self.assertIn("if (!output)", source)
        self.assertIn("reject_linked_components", source)
        self.assertIn("kernel telemetry directory must be empty", (ROOT / "src" / "main.cpp").read_text(encoding="utf-8"))
        main = (ROOT / "src" / "main.cpp").read_text(encoding="utf-8")
        self.assertIn("enable_local_export", ontology)
        self.assertIn("enable_local_export", main)
        self.assertIn("return local_export_armed_slot();", ontology)
        self.assertNotIn("reset_public_kernel_telemetry_environment", main)
        self.assertNotIn("unsetenv", main)
        self.assertIn("private diagnostics remain local", (ROOT / "README.md").read_text(encoding="utf-8"))
        self.assertIn("--kernel-telemetry", (ROOT / "src" / "main.cpp").read_text(encoding="utf-8"))
        self.assertNotIn("curl", source.lower())
        self.assertNotIn("urlopen", source.lower())

    def test_optional_hf_git_cache_is_ignored_and_documented(self) -> None:
        ignored_cache_path = ".local-cache/hf-git/huggingface/token"
        result = subprocess.run(
            [
                "git",
                "-c",
                f"safe.directory={ROOT}",
                "-C",
                str(ROOT),
                "check-ignore",
                "--no-index",
                "-q",
                "--",
                ignored_cache_path,
            ],
            check=False,
        )
        self.assertEqual(result.returncode, 0)

        guide = (ROOT / "docs" / "hf-git-cache.md").read_text(encoding="utf-8")
        self.assertIn("hf auth login", guide)
        self.assertIn("credential.helper store", guide)
        self.assertIn("does not add an HF or PyTorch dependency", guide)
        self.assertTrue((ROOT / "scripts" / "enable_hf_git_cache.ps1").is_file())

    def test_boundary_scans_the_staged_index(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "configs" / "public").mkdir(parents=True)
            (root / "configs" / "public" / "capabilities.json").write_text(
                json.dumps(
                    {
                        "profiles": {
                            "cpu-smoke": {
                                "backend": "cpu",
                                "enabled": False,
                                "supported_optimizers": [],
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            tracked = root / "tracked.txt"
            tracked.write_text("clean\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(root), "init", "--quiet"], check=True)
            subprocess.run(
                [
                    "git",
                    "-c",
                    "safe.directory=*",
                    "-C",
                    str(root),
                    "add",
                    "--",
                    "configs/public/capabilities.json",
                    "tracked.txt",
                ],
                check=True,
            )
            tracked.write_text(f"hf_{'A' * 24}\n", encoding="utf-8")
            subprocess.run(
                [
                    "git",
                    "-c",
                    "safe.directory=*",
                    "-C",
                    str(root),
                    "add",
                    "--",
                    "tracked.txt",
                ],
                check=True,
            )
            tracked.write_text("clean\n", encoding="utf-8")

            findings = check_boundary(root)

        self.assertIn(
            "token-shaped Hugging Face credential in tracked.txt (staged index)",
            findings,
        )

    def test_boundary_rejects_private_kernel_sources_and_instructions(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "configs" / "public").mkdir(parents=True)
            (root / "configs" / "public" / "capabilities.json").write_text(
                json.dumps(
                    {
                        "profiles": {
                            "cpu-smoke": {
                                "backend": "cpu",
                                "enabled": False,
                                "supported_optimizers": [],
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            private_source = root / "kernels" / "fp4.cu"
            private_source.parent.mkdir(parents=True)
            private_source.write_text(
                'asm volatile("' + "wgmma." + "mma_async.sync.aligned.m64n64k32" + '");\n',
                encoding="utf-8",
            )
            subprocess.run(["git", "-C", str(root), "init", "--quiet"], check=True)

            findings = check_boundary(root)

        self.assertTrue(any("private/generated path is publishable" in item for item in findings))
        self.assertTrue(any("private kernel instruction" in item for item in findings))

    def test_boundary_rejects_legacy_private_native_identifier(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "configs" / "public").mkdir(parents=True)
            (root / "configs" / "public" / "capabilities.json").write_text(
                json.dumps({
                    "profiles": {
                        "cpu-smoke": {
                            "backend": "cpu",
                            "enabled": False,
                            "supported_optimizers": [],
                        }
                    }
                }),
                encoding="utf-8",
            )
            private_reference = root / "legacy.txt"
            private_reference.write_text("IDA " + "Train " + "v2 private profile\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(root), "init", "--quiet"], check=True)

            findings = check_boundary(root)

        self.assertTrue(any("legacy private native identifier" in item for item in findings))

    def test_boundary_rejects_legacy_identifier_inside_markdown_code(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "configs" / "public").mkdir(parents=True)
            (root / "configs" / "public" / "capabilities.json").write_text(
                json.dumps({
                    "profiles": {
                        "cpu-smoke": {
                            "backend": "cpu",
                            "enabled": False,
                            "supported_optimizers": [],
                        }
                    }
                }),
                encoding="utf-8",
            )
            private_reference = root / "migration.md"
            private_reference.write_text(
                "`" + "IDA" + "-TRAIN-" + "V2" + "`\n", encoding="utf-8"
            )
            subprocess.run(["git", "-C", str(root), "init", "--quiet"], check=True)

            findings = check_boundary(root)

        self.assertTrue(any("legacy private native identifier" in item for item in findings))

    def test_boundary_rejects_private_adapter_identifier(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "configs" / "public").mkdir(parents=True)
            (root / "configs" / "public" / "capabilities.json").write_text(
                json.dumps({
                    "profiles": {
                        "cpu-smoke": {
                            "backend": "cpu",
                            "enabled": False,
                            "supported_optimizers": [],
                        }
                    }
                }),
                encoding="utf-8",
            )
            private_reference = root / "adapter.txt"
            private_reference.write_text("v2" + "_native\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(root), "init", "--quiet"], check=True)

            findings = check_boundary(root)

        self.assertTrue(any("private adapter identifier" in item for item in findings))

    def test_boundary_rejects_concrete_private_adapter_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "configs" / "public").mkdir(parents=True)
            (root / "configs" / "public" / "capabilities.json").write_text(
                json.dumps({
                    "profiles": {
                        "cpu-smoke": {
                            "backend": "cpu",
                            "enabled": False,
                            "supported_optimizers": [],
                        }
                    }
                }),
                encoding="utf-8",
            )
            (root / ("private" + "_native.py")).write_text("# deployment-only\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(root), "init", "--quiet"], check=True)

            findings = check_boundary(root)

        self.assertTrue(any("private/generated path is publishable" in item for item in findings))

    def test_boundary_rejects_tracked_private_runtime_paths(self) -> None:
        for relative in ("private-runtime/package.bundle", ".private-runtime/package.bundle",
                         "licensed-runtime/package.bundle", "licensing-only/product.json"):
            with self.subTest(relative=relative), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                (root / "configs" / "public").mkdir(parents=True)
                (root / "configs" / "public" / "capabilities.json").write_text(
                    json.dumps({
                        "profiles": {
                            "cpu-smoke": {
                                "backend": "cpu",
                                "enabled": False,
                                "supported_optimizers": [],
                            }
                        }
                    }),
                    encoding="utf-8",
                )
                private_runtime = root / relative
                private_runtime.parent.mkdir(parents=True)
                private_runtime.write_bytes(b"deployment-only")
                (root / ".gitignore").write_text(
                    "/private-runtime/\n/.private-runtime/\n", encoding="utf-8"
                )
                subprocess.run(["git", "-C", str(root), "init", "--quiet"], check=True)
                subprocess.run(
                    ["git", "-c", "safe.directory=*", "-C", str(root), "add", "--force", "--", relative],
                    check=True,
                )

                findings = check_boundary(root)

            self.assertIn(
                f"private/generated path is publishable: {relative}",
                findings,
            )

    def test_history_mode_rejects_reachable_private_source_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "configs" / "public").mkdir(parents=True)
            (root / "configs" / "public" / "capabilities.json").write_text(
                json.dumps({
                    "profiles": {
                        "cpu-smoke": {
                            "backend": "cpu",
                            "enabled": False,
                            "supported_optimizers": [],
                        }
                    }
                }),
                encoding="utf-8",
            )
            private = root / "kernels" / "attention_wgmma.cu"
            private.parent.mkdir()
            private.write_text("private", encoding="utf-8")
            subprocess.run(["git", "-C", str(root), "init", "--quiet"], check=True)
            subprocess.run(["git", "-C", str(root), "config", "user.name", "boundary-test"], check=True)
            subprocess.run(["git", "-C", str(root), "config", "user.email", "boundary@example.invalid"], check=True)
            subprocess.run(["git", "-C", str(root), "add", "--all"], check=True)
            subprocess.run(["git", "-C", str(root), "commit", "--quiet", "-m", "fixture"], check=True)
            private.unlink()
            findings = check_boundary(root, include_history=True)

        self.assertIn(
            "private/generated path is reachable in Git history: kernels/attention_wgmma.cu",
            findings,
        )

    def test_history_mode_rejects_deleted_private_runtime_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "configs" / "public").mkdir(parents=True)
            (root / "configs" / "public" / "capabilities.json").write_text(
                json.dumps({
                    "profiles": {
                        "cpu-smoke": {
                            "backend": "cpu",
                            "enabled": False,
                            "supported_optimizers": [],
                        }
                    }
                }),
                encoding="utf-8",
            )
            private = root / "private-runtime" / "package.bundle"
            private.parent.mkdir()
            private.write_bytes(b"deployment-only")
            subprocess.run(["git", "-C", str(root), "init", "--quiet"], check=True)
            subprocess.run(["git", "-C", str(root), "config", "user.name", "boundary-test"], check=True)
            subprocess.run(["git", "-C", str(root), "config", "user.email", "boundary@example.invalid"], check=True)
            subprocess.run(["git", "-C", str(root), "add", "--all"], check=True)
            subprocess.run(["git", "-C", str(root), "commit", "--quiet", "-m", "fixture"], check=True)
            private.unlink()
            findings = check_boundary(root, include_history=True)

        self.assertIn(
            "private/generated path is reachable in Git history: private-runtime/package.bundle",
            findings,
        )

    def test_history_mode_rejects_deleted_credential_blob(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "configs" / "public").mkdir(parents=True)
            (root / "configs" / "public" / "capabilities.json").write_text(
                json.dumps({
                    "profiles": {
                        "cpu-smoke": {
                            "backend": "cpu",
                            "enabled": False,
                            "supported_optimizers": [],
                        }
                    }
                }),
                encoding="utf-8",
            )
            secret = root / "old.txt"
            secret.write_text(f"hf_{'A' * 24}\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(root), "init", "--quiet"], check=True)
            subprocess.run(["git", "-C", str(root), "config", "user.name", "boundary-test"], check=True)
            subprocess.run(["git", "-C", str(root), "config", "user.email", "boundary@example.invalid"], check=True)
            subprocess.run(["git", "-C", str(root), "add", "--all"], check=True)
            subprocess.run(["git", "-C", str(root), "commit", "--quiet", "-m", "fixture"], check=True)
            secret.unlink()
            findings = check_boundary(root, include_history=True)

        self.assertTrue(any("token-shaped Hugging Face credential" in item for item in findings))

    def test_ignored_cache_git_metadata_does_not_fail_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "configs" / "public").mkdir(parents=True)
            (root / "configs" / "public" / "capabilities.json").write_text(
                json.dumps(
                    {
                        "profiles": {
                            "cpu-smoke": {
                                "backend": "cpu",
                                "enabled": False,
                                "supported_optimizers": [],
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            (root / ".gitignore").write_text("/.local-cache/hf-git/*\n", encoding="utf-8")
            (root / ".local-cache" / "hf-git" / "repos" / "model" / ".git").mkdir(parents=True)
            (root / "outside" / ".git").mkdir(parents=True)
            subprocess.run(["git", "-C", str(root), "init", "--quiet"], check=True)

            findings = check_boundary(root)

        self.assertNotIn(
            "nested Git metadata: .local-cache/hf-git/repos/model/.git",
            findings,
        )
        self.assertIn("nested Git metadata: outside/.git", findings)


if __name__ == "__main__":
    unittest.main()
