# Execution lessons and current boundaries

This note records general engineering lessons considered for the standalone
runtime. It does not import a separately licensed runtime, its architecture,
datasets, model artifacts, kernels, measurements, or promotion authority.
Historical evidence from another runtime is not a Foundry execution receipt.

## Checkpoint identity and optimizer ownership

- Reject duplicate JSON object keys in checkpoint headers, including nested
  metadata and tensor descriptors. Otherwise a viewer and a loader can select
  different values from the same bytes. Apply this check before optimizer
  counters or tensor copies are admitted.
- Keep optimizer ownership tied to the actual trainable parameter identities
  and their ordering. Excluding frozen parameters from optimizer state can
  reduce memory, but a checkpoint whose named layout differs needs an explicit
  migration. Equal parameter counts alone do not establish a valid mapping.
- A model file, optimizer file, data cursor, and execution plan are distinct
  members of a resume generation. Publication, validation, reload, subsequent
  update and human acceptance are separate evidence boundaries.

The native loaders and local checkpoint inspection now use the same bounded
duplicate-key header check. The optimizer loader delays updating its counters
and cursor until all of its tensor reads and copies complete. A failed load
can still have modified device tensors: callers must discard that candidate.
Native tensor reads also reject reversed, overflowing, out-of-file and
unseekable spans before seeking. This per-span check does not yet establish
that distinct tensor ranges cannot overlap or that the entire file is an
exact owned tensor layout.
The trainable-only optimizer layout is a future contract, not a change to the
native allocator or checkpoint schema. The two-file checkpoint remains a
non-atomic pair; the new header check does not establish exact resume.

## Sparse execution and measurements

- Sparse stored structure alone does not show that inactive work was skipped.
  A scheduler needs an explicit route/ownership contract, output and gradient
  parity, and measured dispatch work under matched inputs.
- Measure model state, optimizer state, activations, workspace and peak device
  allocations separately. Planner estimates are not measured device capacity.
- Compare the same model, data, seed, precision roles, optimizer age and actual
  completed work; distinguish initialization, pre-update probes, optimizer
  updates, checkpoint continuation, behavioral evaluation and promotion.
- Preserve adverse and inconclusive results. A lower loss or a suppressed
  response alone does not prove improved capability; use matched negative and
  behavioral controls and preserve independent human promotion authority.

Foundry's existing forward tape, route store, scheduler and optimizer ownership
contracts do not by themselves drive the CUDA trainer. No new sparse kernel,
precision mode, architecture adapter, hardware support, performance claim,
evaluation result or release decision follows from this note.

## Integration checks still required

Compile the final source and run focused malformed/duplicate-key, legacy
header, depth/size-bound, tensor-span and valid-header cases. On an authorized CUDA device,
exercise each native loader, late tensor or copy failure, metadata publication,
and matching/mismatching checkpoint pairs. Verify recovery and subsequent
optimizer updates using independently checked artifacts before claiming resume.
Benchmark any trainable-only or sparse scheduler implementation separately;
do not infer it from these contracts.
