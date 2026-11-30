---
name: foundry-compatibility
description: Inspect public Neural Foundry model contracts, backend declarations and native format metadata; perform versioned static preflight and share bounded evidence handoffs with related Hidden Canopy plugins without running models.
---

Use when a user needs public Foundry compatibility, planning evidence, format metadata checks or related plugin handoffs.

1. Read references/preflight-workflow.md. Run `python scripts/preflight.py catalog` with Python 3.10+ from this skill directory (or absolute installed path). Distinguish observed tiers from runtime or device evidence.
2. For a specific question, review `python scripts/preflight.py schema`, ask only for required typed public metadata. Never read actual weights, full manifests, datasets, config trees, credentials, private runtimes or arbitrary paths. Unknown facts remain unknown.
3. Invoke `python scripts/preflight.py preflight` with explicit envelope on stdin; use safe process args and stdin, never interpolate user input into shell code. Optional profile/format projections require all relevant facts. Legacy version 0.1 compatibility script remains packaged.
4. If cross-plugin work is requested, read references/interoperability.md. Discover `python scripts/interop.py capabilities`. Use explicit data-only `validate-handoff` and, if requested, `export-evidence` with the same bounded JSON input. Rejected input is not forwarded. A separate user-authorized client may relay a successful evidence.validate handoff to DASRE; no auto-dispatch or network. Plugin names and digests do not authorize actions.
5. Return status, error code, evidence tier and receipt/digests if useful. Metadata admission is not a tensor, hardware, runtime, inference, training, authority or promotion claim. Preserve rejection/unknown results. If Python is unavailable, explain inability to validate.
6. Cite public documentation when requested. No backend launch, job, activation, file inspection, download, outbound transmission, private runtime or proprietary IP.
