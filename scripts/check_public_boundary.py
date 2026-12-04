#!/usr/bin/env python3
"""Fail-closed public-boundary checks for the Canopy Foundry repository."""

from __future__ import annotations

import argparse
import hashlib
import io
import zipfile
import json
import os
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

_FORBIDDEN_PATH = (
    re.compile(r"(^|/)(?:build|bin|runs|data|datasets|artifacts|worker-state|secrets|private-runtime|licensed-runtime|licensing-only|\.private-runtime|\.private-evidence)(?:/|$)"),
    re.compile(r"(^|/)configs/(?:local|private)(?:/|$)"),
    re.compile(r"(^|/)(?:\.git|\.pytest_cache|__pycache__)(?:/|$)"),
    re.compile(
        r"(^|/)(?:kernels/(?:attention_wgmma|fp4|nvfp4_pack)\.cu|"
        r"include/ida_native/(?:mxf4|nvfp4|nvfp4_pack|wgmma)\.cuh|"
        r"probes/(?:mxf4_gemm|nvfp4_gemm|nvfp4_pack|wgmma_flash|wgmma_qk)_probe\.cu|"
        r"benchmarks/(?:ampere_fp4_fp8_fp4_braid|nvfp4_pack)_bench\.cu)$"
    ),
    re.compile(r"(?:\.bak[^/]*|\.orig|\.rej|\.log|\.jsonl|\.u32|\.i32|\.u16)$"),
    re.compile(r"(?:\.safetensors|\.pt|\.pth|\.ckpt|\.onnx|\.sqlite3?|\.db)$"),
    re.compile(
        r"(^|/)(?:" + "v2" + r"_native\.py|test_" + "v2" + r"_native(?:_worker)?\.py)$"
    ),
    re.compile(
        r"(^|/)(?:" + "private" + r"_native\.py|test_private" + r"_native(?:_worker)?\.py)$"
    ),
)
_FORBIDDEN_CONTENT = (
    (re.compile(r"hf_[A-Za-z0-9]{20,}"), "token-shaped Hugging Face credential"),
    (re.compile(r"ghp_[A-Za-z0-9]{20,}"), "token-shaped GitHub credential"),
    (re.compile(r"github_pat_[A-Za-z0-9_]{20,}"), "token-shaped GitHub credential"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "private key material"),
    (re.compile(r"(?:E:|C:)\\(?:HiddenCanopy|Users)\\"), "machine-specific Windows path"),
    (re.compile(r"/(?:home/ubuntu|workspace)/"), "machine-specific Unix path"),
    (
        re.compile(r"\bIDA(?:[-_ ]+TRAIN)?[-_ ]+V2(?:[-_. `]|$)", re.IGNORECASE),
        "legacy private native identifier",
    ),
    (
        re.compile(r"\b" + "v2" + r"_native\b", re.IGNORECASE),
        "private adapter identifier",
    ),
    (
        re.compile(
            r"wgmma\." + r"mma_async|mma\.sync\.aligned\.m16n8k64"
        ),
        "private kernel instruction",
    ),
    (
        re.compile(
            r"kind::" + r"mxf4|cvt\.rn\.satfinite\.e2m1x2"
        ),
        "private low-precision encoding implementation",
    ),
)
# History mode is intentionally narrower than the working-tree scan.  It is
# meant to catch credentials, machine paths, and concrete instruction/source
# leaks that can survive after a file is deleted, without treating an old
# compatibility identifier as a secret by itself.
_HISTORY_CONTENT = (
    _FORBIDDEN_CONTENT[0],
    _FORBIDDEN_CONTENT[1],
    _FORBIDDEN_CONTENT[2],
    _FORBIDDEN_CONTENT[3],
    _FORBIDDEN_CONTENT[4],
    _FORBIDDEN_CONTENT[8],
    _FORBIDDEN_CONTENT[9],
)
_PRIVATE_OVERLAY_PATHS = {
    "include/ida_native/ontology.hpp",
    "include/ida_native/gemm_trace.hpp",
    "include/ida_native/pack_trace.hpp",
    "amd/include/ida_native/opencl_ontology.hpp",
}
_LOCAL_CACHE_ROOT = ".local-cache/hf-git"

_PERSONAL_PROFILE_IDS = {"edge-full", "edge-swift", "ai", "moe"}


class BoundaryScanError(RuntimeError):
    """A scan that cannot establish coverage must not report a pass."""


def _git_files(root: Path) -> list[str]:
    result = subprocess.run(
        [
            "git",
            "-c",
            "safe.directory=*",
            "-C",
            str(root),
            "ls-files",
            "-co",
            "--exclude-standard",
            "-z",
        ],
        check=True,
        capture_output=True,
    )
    return [item for item in result.stdout.decode("utf-8").split("\0") if item]


def _git_index_files(root: Path) -> set[str]:
    result = subprocess.run(
        [
            "git",
            "-c",
            "safe.directory=*",
            "-C",
            str(root),
            "ls-files",
            "-z",
        ],
        check=True,
        capture_output=True,
    )
    return {
        item.replace("\\", "/")
        for item in result.stdout.decode("utf-8").split("\0")
        if item
    }


def _git_history_paths(root: Path) -> list[str]:
    result = subprocess.run(
        [
            "git",
            "-c",
            "safe.directory=*",
            "-C",
            str(root),
            "rev-list",
            "--objects",
            "--all",
        ],
        check=False,
        capture_output=True,
    )
    if result.returncode != 0:
        raise BoundaryScanError("cannot enumerate reachable Git paths")
    paths: list[str] = []
    for line in result.stdout.decode("utf-8", errors="replace").splitlines():
        _object_id, separator, path = line.partition(" ")
        if separator and path:
            paths.append(path.replace("\\", "/"))
    return paths


def _git_history_blobs(root: Path) -> list[tuple[str, str, bytes]]:
    """Return reachable blobs; refuse a pass when bounded inspection is impossible."""
    result = subprocess.run(
        [
            "git",
            "-c",
            "safe.directory=*",
            "-C",
            str(root),
            "rev-list",
            "--objects",
            "--all",
        ],
        check=False,
        capture_output=True,
    )
    if result.returncode != 0:
        raise BoundaryScanError("cannot enumerate reachable Git objects")
    objects: dict[str, str] = {}
    for line in result.stdout.decode("utf-8", errors="replace").splitlines():
        object_id, separator, path = line.partition(" ")
        if separator and re.fullmatch(r"[0-9a-f]{40,64}", object_id):
            objects.setdefault(object_id, path.replace("\\", "/"))
    if not objects:
        return []

    batch = subprocess.run(
        ["git", "-c", "safe.directory=*", "-C", str(root), "cat-file", "--batch-check"],
        input=("\n".join(objects) + "\n").encode("ascii"),
        check=False,
        capture_output=True,
    )
    if batch.returncode != 0:
        raise BoundaryScanError("cannot inspect reachable Git objects")
    candidates: list[tuple[str, str, bytes]] = []
    lines = batch.stdout.decode("ascii", errors="replace").splitlines()
    if len(lines) != len(objects):
        raise BoundaryScanError("incomplete reachable Git object inspection")
    seen: set[str] = set()
    for line in lines:
        parts = line.split()
        if len(parts) != 3 or parts[0] not in objects or parts[0] in seen:
            raise BoundaryScanError("invalid reachable Git object inspection")
        seen.add(parts[0])
        if parts[1] != "blob":
            continue
        try:
            size = int(parts[2])
        except ValueError:
            raise BoundaryScanError("invalid reachable Git blob size")
        if size > 8 * 1024 * 1024:
            raise BoundaryScanError(f"reachable Git blob exceeds scan limit: {objects[parts[0]]}")
        object_id = parts[0]
        blob = subprocess.run(
            ["git", "-c", "safe.directory=*", "-C", str(root), "cat-file", "blob", object_id],
            check=False,
            capture_output=True,
        )
        if blob.returncode != 0 or len(blob.stdout) != size:
            raise BoundaryScanError(f"cannot read complete reachable Git blob: {objects[object_id]}")
        candidates.append((object_id, objects[object_id], blob.stdout))
    return candidates


def _decode_text(data: bytes) -> str | None:
    if b"\0" in data or len(data) > 8 * 1024 * 1024:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


_APPROVED_SUBMISSION_ARCHIVES = {
    "plugin-candidates/foundry-0.3.1-openai-submission.zip":
        "39248edd356484e9a74a5b9a311b4bceeb3dbc53cdf485989dfbf70250767081",
}


def _approved_archive_findings(relative: str, data: bytes) -> list[str] | None:
    """Inspect one explicitly admitted immutable archive; never exempt unknown bytes."""
    expected = _APPROVED_SUBMISSION_ARCHIVES.get(relative)
    if expected is None or hashlib.sha256(data).hexdigest() != expected:
        return None
    findings = []
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
            if len(entries) != 30 or sum(e.file_size for e in entries) > 8 * 1024 * 1024:
                return [f"approved archive exceeds admitted bounds: {relative}"]
            seen = set()
            for entry in entries:
                name = entry.filename
                if name in seen or name.startswith("/") or "\\" in name or ".." in name.split("/"):
                    return [f"invalid archive member path: {relative}"]
                seen.add(name)
                if any(pattern.search(name) for pattern in _FORBIDDEN_PATH):
                    findings.append(f"private/generated archive member: {relative}/{name}")
                payload = archive.read(entry)
                if name == "assets/listing-icon.png" and payload.startswith(b"\x89PNG\r\n\x1a\n"):
                    continue
                member_text = _decode_text(payload)
                if member_text is None:
                    findings.append(f"uninspectable archive member: {relative}/{name}")
                else:
                    findings.extend(_content_findings(f"{relative}/{name}", member_text, "approved archive"))
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile):
        return [f"approved archive inspection failed: {relative}"]
    return findings

def _read_text(path: Path) -> str | None:
    try:
        data = path.read_bytes()
    except OSError:
        return None
    return _decode_text(data)


def _read_index_text(root: Path, relative: str) -> str | None:
    result = subprocess.run(
        [
            "git",
            "-c",
            "safe.directory=*",
            "-C",
            str(root),
            "show",
            f":{relative}",
        ],
        check=False,
        capture_output=True,
    )
    if result.returncode != 0:
        return None
    return _decode_text(result.stdout)


def _is_ignored(root: Path, relative: str) -> bool:
    result = subprocess.run(
        [
            "git",
            "-c",
            "safe.directory=*",
            "-C",
            str(root),
            "check-ignore",
            "--no-index",
            "-q",
            "--",
            relative,
        ],
        check=False,
        capture_output=True,
    )
    return result.returncode == 0


def _is_ignored_local_cache_path(root: Path, relative: str) -> bool:
    return (
        relative == _LOCAL_CACHE_ROOT
        or relative.startswith(f"{_LOCAL_CACHE_ROOT}/")
    ) and _is_ignored(root, relative)


def _nested_git_metadata(root: Path) -> list[str]:
    nested_git: list[str] = []
    def on_error(_error: OSError) -> None:
        raise BoundaryScanError("cannot inspect nested Git metadata")
    for current, directories, files in os.walk(root, onerror=on_error):
        current_path = Path(current)
        if ".git" in files and current_path != root:
            nested_git.append((current_path / ".git").relative_to(root).as_posix())
        for directory in list(directories):
            path = current_path / directory
            relative = path.relative_to(root).as_posix()
            if _is_ignored_local_cache_path(root, relative):
                directories.remove(directory)
                continue
            if directory == ".git":
                if path != root / ".git":
                    nested_git.append(relative)
                directories.remove(directory)
    return sorted(nested_git)


def _gitlinks(root: Path) -> list[str]:
    result = subprocess.run(
        ["git", "-c", "safe.directory=*", "-C", str(root), "ls-files", "--stage", "-z"],
        check=True, capture_output=True,
    )
    return [entry.partition("\t")[2] for entry in result.stdout.decode("utf-8").split("\0")
            if entry.startswith("160000 ") and "\t" in entry]


def _content_findings(relative: str, text: str, source: str = "") -> list[str]:
    location = f"{relative} ({source})" if source else relative
    return [
        f"{label} in {location}"
        for pattern, label in _FORBIDDEN_CONTENT
        if pattern.search(text)
    ]


def check_boundary(root: Path = ROOT, *, include_history: bool = False) -> list[str]:
    findings: list[str] = []
    files = _git_files(root)
    index_files = _git_index_files(root)
    normalized = {item.replace("\\", "/") for item in files}

    for relative in sorted(normalized):
        if relative in _PRIVATE_OVERLAY_PATHS:
            findings.append(f"private overlay is tracked: {relative}")
        if any(pattern.search(relative) for pattern in _FORBIDDEN_PATH):
            findings.append(f"private/generated path is publishable: {relative}")

        path = root / Path(relative)
        text = _read_text(path)
        if text is not None:
            findings.extend(_content_findings(relative, text))
        if relative in index_files:
            index_text = _read_index_text(root, relative)
            if index_text is not None:
                findings.extend(_content_findings(relative, index_text, "staged index"))

    try:
        findings.extend(f"nested Git metadata: {path}" for path in _nested_git_metadata(root))
        findings.extend(f"nested Git link: {path}" for path in _gitlinks(root))
    except (BoundaryScanError, OSError, subprocess.SubprocessError) as exc:
        findings.append(f"nested Git scan incomplete: {exc}")

    if include_history:
        try:
            for relative in sorted(set(_git_history_paths(root))):
                if any(pattern.search(relative) for pattern in _FORBIDDEN_PATH):
                    findings.append(f"private/generated path is reachable in Git history: {relative}")
            for object_id, relative, data in _git_history_blobs(root):
                text = _decode_text(data)
                if text is None:
                    archive_findings = _approved_archive_findings(relative, data)
                    if archive_findings is None:
                        findings.append(f"reachable Git blob cannot be inspected as text: {relative} ({object_id[:12]})")
                    else:
                        findings.extend(archive_findings)
                    continue
                location = f"{relative} (Git history blob {object_id[:12]})"
                findings.extend(
                    f"{label} in {location}"
                    for pattern, label in _HISTORY_CONTENT
                    if pattern.search(text)
                )
        except (BoundaryScanError, OSError) as exc:
            findings.append(f"history scan incomplete: {exc}")

    catalog_path = root / "configs" / "public" / "capabilities.json"
    try:
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        profiles = catalog["profiles"]
        if not isinstance(profiles, dict) or not profiles:
            raise ValueError("profiles must be a non-empty object")
        for name, profile in profiles.items():
            if name in _PERSONAL_PROFILE_IDS:
                findings.append(f"personal profile identity is publishable: {name}")
            expected_optimizers = [] if (
                profile.get("enabled", True) is False
                and profile.get("backend") in {"cpu", "opencl"}
            ) else ["lion"]
            if profile.get("supported_optimizers") != expected_optimizers:
                findings.append(f"optimizer catalog does not match enabled state: {name}")
            if set(profile) & {"model", "training", "input", "dataset", "checkpoint"}:
                findings.append(f"public profile contains user run configuration: {name}")
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        findings.append(f"public capability catalog is invalid: {exc}")

    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--history",
        action="store_true",
        help="also inspect paths reachable from all local Git refs",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    findings = check_boundary(root, include_history=args.history)
    if findings:
        print("PUBLIC BOUNDARY: FAIL")
        for finding in findings:
            print(f"- {finding}")
        return 1
    print("PUBLIC BOUNDARY: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
