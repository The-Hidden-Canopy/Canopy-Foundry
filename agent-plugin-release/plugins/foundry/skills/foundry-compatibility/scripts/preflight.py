"""Deterministic public Foundry metadata preflight. No networking or model access."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
from model_contracts import MODEL_CONTRACTS, ModelContractError, validate_model_shape

ROOT = Path(__file__).parent
VERSION = "0.2.0"
MAX_INPUT = 32768
SCHEMA = "canopy-foundry-metadata-preflight.v1"
RESULT = "canopy-foundry-metadata-receipt.v1"
LIMIT = "Static metadata only. No tensor, file, hardware, execution, inference, training, authority, or promotion attestation."
CATALOG = json.loads((ROOT / "capabilities.json").read_text(encoding="utf-8"))
SHAPE = {"architecture_contract", "generic_moe_num_experts", "generic_moe_top_k", "generic_moe_expert_width", "generic_moe_shared_expert_width"}
FORMAT = {"mode", "architecture_contract", "header_format", "weights_file", "weights_dtype", "orientation", "model_file_present", "manifest_file_present", "optimizer_file_present", "checkpoint_resumable"}

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")

def sha(value):
    return hashlib.sha256(canonical(value)).hexdigest()

def duplicate_guard(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise CheckFailure("duplicate_key")
        obj[key] = value
    return obj

class CheckFailure(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)

def demand(ok, code):
    if not ok:
        raise CheckFailure(code)

def keys(value, required, optional=()):
    demand(isinstance(value, dict), "invalid_object")
    demand(not set(value)-set(required)-set(optional), "unknown_field")
    demand(set(required).issubset(value), "missing_field")

def number(value):
    return type(value) is int and 0 <= value <= 2**31-1

def contract_check(contract, shape):
    demand(isinstance(contract, str) and contract in MODEL_CONTRACTS, "unsupported_contract")
    keys(shape, (), SHAPE)
    for name, value in shape.items():
        if name == "architecture_contract":
            demand(isinstance(value, str) and value in MODEL_CONTRACTS, "unsupported_contract")
        else:
            demand(number(value), "invalid_numeric_metadata")
    try:
        result = validate_model_shape(contract, shape)
    except ModelContractError:
        raise CheckFailure("incompatible_model_metadata")
    return result

def profile_check(contract, profile):
    keys(profile, {"id", "precision", "optimizer", "attention"})
    name = profile["id"]
    demand(isinstance(name, str) and name in CATALOG["profiles"], "unknown_profile")
    declared = CATALOG["profiles"][name]
    demand(declared.get("enabled", True), "profile_disabled")
    demand(contract in declared["model_contract_ids"], "profile_contract_not_declared")
    for key, catalog_key, err in (("precision","supported_precisions","precision_not_declared"), ("optimizer","supported_optimizers","optimizer_not_declared"), ("attention","supported_attention","attention_not_declared")):
        demand(isinstance(profile[key],str) and profile[key] in declared[catalog_key], err)
    return {"profile_id": name, "backend": declared["backend"], "channel": declared["channel"], "basis": "bundled public declaration"}

def format_check(contract, fmt):
    keys(fmt, {"mode", "architecture_contract", "header_format", "weights_file", "weights_dtype", "orientation", "model_file_present", "manifest_file_present"}, {"optimizer_file_present", "checkpoint_resumable"})
    demand(fmt["mode"] in ("base_model", "resume"), "invalid_format_mode")
    for f in ("model_file_present", "manifest_file_present", "optimizer_file_present", "checkpoint_resumable"):
        if f in fmt:
            demand(type(fmt[f]) is bool, "invalid_boolean_metadata")
    demand(fmt["architecture_contract"] == contract and fmt["header_format"] == contract, "format_contract_mismatch")
    demand(fmt["weights_file"] == "model.safetensors", "weights_filename_not_native")
    demand(fmt["weights_dtype"] == "BF16" and fmt["orientation"] == "native_row_major", "format_not_native")
    demand(fmt["model_file_present"] and fmt["manifest_file_present"], "declared_artifact_missing")
    if fmt["mode"] == "resume":
        demand(fmt.get("optimizer_file_present") is True, "declared_optimizer_missing")
        demand(fmt.get("checkpoint_resumable") is True, "resumability_not_declared")
    return {"mode": fmt["mode"], "basis": "user-supplied metadata projection; no files inspected"}

def check(envelope):
    keys(envelope, {"schema", "contract", "shape"}, {"profile", "format"})
    demand(envelope["schema"] == SCHEMA, "unsupported_schema")
    contract = envelope["contract"]
    evidence = {"model": contract_check(contract, envelope["shape"])}
    if "profile" in envelope:
        evidence["profile"] = profile_check(contract, envelope["profile"])
    if "format" in envelope:
        evidence["format"] = format_check(contract, envelope["format"])
    return evidence

def receipt(status, code, payload=None, evidence=None):
    out = {"schema": RESULT, "tool_version": VERSION, "status": status, "code": code,
           "catalog_sha256": sha(CATALOG), "validator_sha256": hashlib.sha256((ROOT/"model_contracts.py").read_bytes()).hexdigest(),
           "limitation": LIMIT}
    if payload is not None:
        out["input_sha256"] = sha(payload)
    if evidence is not None:
        out["evidence"] = evidence
    out["receipt_id"] = sha(out)
    return out

def parse_input():
    raw = sys.stdin.buffer.read(MAX_INPUT+1)
    demand(len(raw) <= MAX_INPUT, "input_too_large")
    try:
        obj = json.loads(raw.decode("utf-8"), object_pairs_hook=duplicate_guard, parse_constant=lambda s: (_ for _ in ()).throw(CheckFailure("nonstandard_json")))
    except CheckFailure:
        raise
    except (ValueError, UnicodeError, RecursionError):
        raise CheckFailure("invalid_json")
    return obj

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("catalog", "preflight", "schema"))
    args=p.parse_args()
    if args.command=="catalog":
        out=receipt("ok","catalog",evidence={"contracts": MODEL_CONTRACTS,"catalog":CATALOG})
    elif args.command=="schema":
        out=json.loads((ROOT.parent/"references"/"preflight.schema.json").read_text(encoding="utf-8"))
    else:
        try:
            payload=parse_input()
            evidence=check(payload)
            out=receipt("metadata_admitted","ok",payload,evidence)
        except CheckFailure as failure:
            # Never reflect rejected, potentially sensitive input or hash it.
            print(json.dumps(receipt("rejected",failure.code),sort_keys=True))
            return 2
    print(json.dumps(out,sort_keys=True,indent=2))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
