# Versioned static metadata workflow

## Authority and boundary

User supplies a small typed projection, never a whole configuration or a local path. No data/weights/backend or runtime access; no network, no model download, no private interface, no file existence verification, no execution authorization. Admission is a statement about metadata and the bundled public catalog, not a runtime or model quality result. Do not convert, fill in missing facts or assume compatibility.

## Commands
- `python scripts/preflight.py catalog`: report public model contracts, catalog and source digests.
- `python scripts/preflight.py schema`: print the supported envelope schema.
- `python scripts/preflight.py preflight`: consume at most 32768 bytes JSON on stdin; return a structured receipt.

## Example envelope (synthetic only)

```json
{
  "schema": "canopy-foundry-metadata-preflight.v1",
  "contract": "hf_gpt2_native_v1",
  "shape": {"architecture_contract": "hf_gpt2_native_v1"},
  "profile": {
    "id": "cuda-local",
    "precision": "legacy_bf16",
    "optimizer": "lion",
    "attention": "scalar_flash"
  },
  "format": {
    "mode": "base_model",
    "architecture_contract": "hf_gpt2_native_v1",
    "header_format": "hf_gpt2_native_v1",
    "weights_file": "model.safetensors",
    "weights_dtype": "BF16",
    "orientation": "native_row_major",
    "model_file_present": true,
    "manifest_file_present": true
  }
}
```

This checks an explicit, self-reported native manifest/header metadata projection. It deliberately does not read the actual manifest or SafeTensors headers. For resume projections require optimizer_file_present and checkpoint_resumable both true; this conservative check is not evidence of optimizer generation, spec hash, lineage, dtype/shape, offsets, checksums, tensor completeness or real resumability. A valid native manifest can still be rejected by this deliberately narrow public preflight. Do not treat this as a SafeTensors parser or converter. Do not ask users to inspect private source or material.

The exact public references are model portability (docs/model-portability.md, blob 22e0ccf8969cee5bd95801b210fb523e57ccb293), README, src/checkpoint.cpp native manifest and header checks, docs/python-wrapper-contract.md (blob 632d8f5bef2a64e0708258e7347139714ca153e3). The public repository describes native training, not a standalone inference API.

## Receipts

Receipt schema canopy-foundry-metadata-receipt.v1. Input digest is included only for admitted input and hashes canonical sorted-key JSON; rejected input is not reflected or hashed. Receipt ID hashes all other receipt fields; deterministic for a given payload and bundled release. Catalog digest is canonical JSON; validator digest is SHA-256 of the packaged validator bytes. This is an integrity fingerprint, not an authenticated signature or execution attestation. Exit code 0 means metadata/catalog result; 2 means rejected.

Error categories: input_too_large, invalid_json, duplicate_key, nonstandard_json, invalid_object, unknown_field, missing_field, unsupported_schema, unsupported_contract, invalid_numeric_metadata, incompatible_model_metadata, unknown_profile, profile_disabled, profile_contract_not_declared, precision_not_declared, optimizer_not_declared, attention_not_declared, invalid_format_mode, invalid_boolean_metadata, format_contract_mismatch, weights_filename_not_native, format_not_native, declared_artifact_missing, declared_optimizer_missing, resumability_not_declared. Never imply unsupported features can be enabled through this plugin.

## Acceptance status

Implemented: static shape validation using unchanged public upstream validator; profile/catalog matching; conservative manifest/header projection; deterministic receipt. Verified locally: unit and process-level tests, package integrity. Not verified: Codex/Claude live installation or directory review; device or actual tensor compatibility. Future separate operator-approved research: true runtime integration if public API becomes supported, outside this package.
