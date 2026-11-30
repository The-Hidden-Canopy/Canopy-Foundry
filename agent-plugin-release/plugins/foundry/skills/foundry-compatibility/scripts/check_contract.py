"""Read-only metadata checking with the public Foundry validator."""
import argparse
import json
import sys
from pathlib import Path
from model_contracts import MODEL_CONTRACTS, validate_model_shape

FIELDS = {"architecture_contract", "generic_moe_num_experts", "generic_moe_top_k", "generic_moe_expert_width", "generic_moe_shared_expert_width"}
LIMIT = "Metadata only; not tensor, hardware, execution, inference, training, or promotion evidence."

def unique_fields(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("Duplicate JSON key")
        obj[key] = value
    return obj

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("catalog")
    check = sub.add_parser("check")
    check.add_argument("contract", choices=sorted(MODEL_CONTRACTS))
    args = parser.parse_args()
    if args.command == "catalog":
        catalog = json.loads(Path(__file__).with_name("capabilities.json").read_text(encoding="utf-8"))
        print(json.dumps({"contracts": MODEL_CONTRACTS, "catalog": catalog, "limitation": LIMIT}, indent=2))
        return 0
    try:
        raw = sys.stdin.buffer.read(16385)
        if len(raw) > 16384:
            raise ValueError("Metadata exceeds input limit")
        shape = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
        if not isinstance(shape, dict) or set(shape) - FIELDS:
            raise ValueError("Only minimal shape fields accepted")
        for field, value in shape.items():
            if field == "architecture_contract":
                if not isinstance(value, str) or value not in MODEL_CONTRACTS:
                    raise ValueError("Unknown architecture contract")
            elif type(value) is not int or not 0 <= value <= 2**31-1:
                raise ValueError("MoE fields must be bounded nonnegative integers")
        result = validate_model_shape(args.contract, shape)
    except (ValueError, UnicodeError, RecursionError):
        print(json.dumps({"admitted": False, "limitation": LIMIT, "reason": "Unsupported or malformed public metadata"}))
        return 2
    print(json.dumps({"admitted": True, **result, "limitation": LIMIT}))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
