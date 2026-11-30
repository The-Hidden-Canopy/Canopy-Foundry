# Hidden Canopy interoperability v1

Use the portable data protocol to compose explicit workflows without coupling tools to each other's implementation. These artifacts could be transported through a caller-approved future MCP bridge; this package does not provide a hosted MCP server, auto-dispatch, executors, or a general-purpose shell.

Discovery: `python scripts/interop.py capabilities`. Machine-readable schemas and capability manifest are at the package root under interop/. Protocol identity is `foundry`; distribution name is `canopy-foundry`. Each operation is static and side-effect-free. Network and backend execution are false.

## Accepting public model metadata

Run `python scripts/interop.py validate-handoff` with an explicit bounded JSON envelope on stdin, using the caller's selected plugin tool only. Sender identity is a declaration, not authorization. Accepted known producer labels: foundry, elucidary, dasre, cartographer, vanta-public-core. They do not establish any claim that these plugins natively create model metadata. Never infer a model contract from source or another plugin unless the user supplies the exact public metadata.

```json
{
  "schema":"hidden-canopy.plugin-handoff.v1",
  "producer":"foundry",
  "consumer":"foundry",
  "operation":"model.preflight",
  "correlation_id":"example-001",
  "input":{
    "schema":"canopy-foundry-metadata-preflight.v1",
    "contract":"hf_gpt2_native_v1",
    "shape":{"architecture_contract":"hf_gpt2_native_v1"}
  }
}
```

The payload is identical to the v0.2 static preflight schema; optional profile and format projections remain available. No content, code, command, executor, opaque authorization token, arbitrary artifact path or URI is accepted. A bounded correlation ID is optional and has no authority. Reject unknown keys, schemas, operations, producers, consumers, invalid metadata and oversized/duplicate/nonstandard JSON. Receipt status accepted means only bounded metadata admitted. Rejected receipts return no evidence and no input hash, and never echo untrusted values.

## Foundry to DASRE

For an admitted input, run `python scripts/interop.py export-evidence` with the same envelope. This recomputes the static Foundry receipt and outputs a new `evidence.validate` handoff addressed to DASRE. It includes only a typed metadata claim: artifact_kind foundry-metadata-receipt, canonical artifact SHA-256, canonical byte length, producer_receipt_id, and status/scope/evidence-tier summary. No original input is shared. Obtain the accompanying receipt using `validate-handoff` on the same input if the user requests optional DASRE artifact verification. A host must explicitly relay output; the plugin does not send anything itself.

DASRE can validate claim structure and, if explicitly supplied the receipt bytes, compare their digest/size/ID. It does not verify a real model, actual hardware, the truth of the metadata, or independent source/authority.

## Stable canonicalization

UTF-8/ASCII JSON (ensure_ascii=true), sorted keys, no insignificant whitespace, separators comma and colon, and no NaN. Hash strings are sha256: plus lowercase 64 hex. receipt_id hashes the receipt with the receipt_id field omitted. input_sha256 hashes the entire admitted handoff. Artifact digest hashes the complete receipt including receipt_id; byte count uses exactly the canonical encoded receipt bytes (not pretty output). Rejected input is never hashed. SHA-256 fingerprints are not signatures, authentication, or authorization. Keep original receipts separately as needed. Do not interpret correlation IDs, plugin labels or digests as permission to perform additional actions.

Implemented/tested: versioned protocol, import guard, static Foundry admission, export and deterministic IDs; standalone tests verify on packaged CLI. Actual inter-plugin interoperability is established only by separately exercising the receiving plugin against emitted data. Host installation, hosted MCP bridge and vendor review remain separate and unverified.


## Verified synthetic inter-plugin example

On November 30, 2026, the actual local Foundry 0.3 candidate CLI emitted a receipt and handoff for the synthetic example, and the separate DASRE 0.3 candidate CLI consumed both successfully. Without the selected receipt it returned metadata_shape_only; with the selected canonical receipt it returned canonical_receipt_consistency_only. Changing the producer input digest while retaining the original claim was rejected with ARTIFACT_DIGEST_MISMATCH (exit 2). These are synthetic test vectors, not a real model validation. The machine-readable examples are under interop/examples/. Use the actual documented producer and receiver CLIs independently to replicate the test; no dispatcher is required.
