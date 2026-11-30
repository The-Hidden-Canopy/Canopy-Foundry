"""Read-only versioned Foundry interoperability; data-only, no dispatch."""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
import preflight

PACKAGE = Path(__file__).resolve().parents[3]
HANDOFF = "hidden-canopy.plugin-handoff.v1"
RECEIPT = "hidden-canopy.plugin-receipt.v1"
PRODUCER = "foundry"
OPERATION = "model.preflight"
PLUGINS = {"foundry","elucidary","dasre","cartographer","vanta-public-core"}
CORRELATION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
MAX_INPUT = 32768

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",",":"), ensure_ascii=True, allow_nan=False).encode("ascii")

def digest(value):
    return "sha256:" + hashlib.sha256(canonical(value)).hexdigest()

class InteropError(ValueError):
    def __init__(self, code):
        self.code=code
        super().__init__(code)

def demand(ok, code):
    if not ok: raise InteropError(code)

def unique(pairs):
    d={}
    for key,value in pairs:
        demand(key not in d, "DUPLICATE_KEY")
        d[key]=value
    return d

def parse(raw):
    demand(len(raw)<=MAX_INPUT,"INPUT_TOO_LARGE")
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=unique,
                          parse_constant=lambda _: (_ for _ in ()).throw(InteropError("NONSTANDARD_JSON")))
    except InteropError:
        raise
    except (UnicodeError,ValueError,RecursionError):
        raise InteropError("INVALID_JSON")

def validate(v):
    required={"schema","producer","consumer","operation","input"}
    demand(isinstance(v,dict),"INVALID_HANDOFF")
    demand(required<=set(v) and not set(v)-required-{"correlation_id"},"INVALID_HANDOFF_FIELDS")
    demand(v["schema"]==HANDOFF,"UNSUPPORTED_HANDOFF_SCHEMA")
    demand(isinstance(v["producer"],str) and v["producer"] in PLUGINS,"UNKNOWN_PRODUCER")
    demand(v["consumer"]==PRODUCER,"WRONG_CONSUMER")
    demand(v["operation"]==OPERATION,"UNSUPPORTED_OPERATION")
    if "correlation_id" in v:
        demand(isinstance(v["correlation_id"],str) and CORRELATION.fullmatch(v["correlation_id"]),"INVALID_CORRELATION_ID")
    try:
        evidence=preflight.check(v["input"])
    except preflight.CheckFailure as exc:
        raise InteropError(exc.code.upper())
    # Echo only validated, enumerated metadata; no raw input/config/path.
    return evidence

def receipt(status, code, handoff=None, evidence=None):
    result={"schema":RECEIPT,"producer":PRODUCER,"operation":OPERATION,
            "status":status,"code":code,"input_sha256":digest(handoff) if handoff is not None else None,
            "evidence":evidence}
    result["receipt_id"]=digest(result)
    return result

def admit(v):
    evidence=validate(v)
    return receipt("accepted","METADATA_ADMITTED",v,{"scope":"static-model-metadata",
        "model":evidence["model"],
        "profile":evidence.get("profile"),
        "format":evidence.get("format"),
        "limitation":preflight.LIMIT})

def export(v):
    r=admit(v)
    result={"schema":HANDOFF,"producer":PRODUCER,"consumer":"dasre","operation":"evidence.validate",
        "input":{"artifact_kind":"foundry-metadata-receipt","artifact_sha256":digest(r),
                 "artifact_bytes":len(canonical(r)),"producer_receipt_id":r["receipt_id"],
                 "summary":{"status":"metadata_admitted","scope":"static-model-metadata",
                            "contract_tier":r["evidence"]["model"]["tier"]}}}
    if "correlation_id" in v: result["correlation_id"]=v["correlation_id"]
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("capabilities","validate-handoff","export-evidence"))
    args=parser.parse_args()
    if args.command=="capabilities":
        out=json.loads((PACKAGE/"interop"/"capabilities.json").read_text(encoding="utf-8"))
    else:
        try:
            value=parse(sys.stdin.buffer.read(MAX_INPUT+1))
            out=admit(value) if args.command=="validate-handoff" else export(value)
        except InteropError as exc:
            print(json.dumps(receipt("rejected",exc.code),sort_keys=True))
            return 2
    print(json.dumps(out,sort_keys=True,indent=2))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
