# Canopy Foundry Public/Local Boundary

Canopy Foundry is the required local/native repository. The Hidden Canopy Hub
is the remote API and authority layer. A separate evidence blackboard is not a
runtime dependency and does not receive runtime imports or direct writes.

Some executable names, include paths, namespaces, and environment variables
retain legacy compatibility identifiers such as `ida_native` and
`NEURAL_FORGE_*`. These are implementation contracts, not additional public
products or authority layers.

## Boundary ownership

| Layer | Owns | Must not receive |
| --- | --- | --- |
| Canopy Foundry | Native C++/CUDA runtime, local assets, request admission, bounded status, opt-in local public telemetry export | Organization authority, promotion decisions, Hub policy, raw or private telemetry, network credentials |
| Hidden Canopy Hub | Authentication, organization/role permissions, job admission, opaque IDs, bounded status API | Local filesystem paths, dataset bytes, checkpoints, private kernels, raw stderr |
| Evidence blackboard | Reference history and evidence | Runtime imports, direct writes, public release dependencies |

## Public repository contents

The published tree may contain:

- native C++/CUDA and portability source;
- public request and capability schemas;
- safe example configurations and deterministic contract fixtures;
- the offline request-admission helper;
- the local worker contract, which publishes bounded status only;
- the bounded local kernel-telemetry contract, which is disabled by default;
- build, test, and boundary-review documentation.

The local admission implementation lives in
`foundry/admission/request_admission.py`. The `api/` directory is now only a
compatibility import and is deliberately not an HTTP API. Neither path may
bind a socket, accept bearer tokens, launch a child process, expose a
telemetry endpoint, or make organization, role, audit, transition, or
promotion decisions. The native executable can write a bounded telemetry
bundle only when an operator explicitly supplies `--kernel-telemetry DIR`; it
never uploads that bundle.

## Local-only contents

These remain on the training machine and are ignored by Git:

- `configs/local/` and `configs/private/`;
- worker bindings and generated request manifests;
- datasets, model weights, checkpoints, binaries, and run output;
- private observability headers and deployment-owned toolchains;
- credentials, certificates, raw stdout/stderr, and detailed/private telemetry.

The public bundle is not generated or tracked by the repository. If an
operator explicitly chooses to share it, `IDA_CLI-Public` validates the fresh
bundle and POSTs it only to the operator-supplied HTTPS endpoint. This is a
transport action, not Hub authorization, audit, or promotion evidence.

## Ported execution work

The `include/canopy_foundry/` port contracts are public only when they remain
backend-neutral, opaque, and fail-closed. Donor source paths, private kernel
implementations, deployment recipes, raw benchmark traces, model data, and
private evidence stay outside this repository. A port ledger may describe the
invariant and the local test that proves it, but it must not disclose donor
source listings or implementation details that belong behind the Hub and the
deployment boundary.

Local references cross the Hub boundary as opaque IDs. The worker resolves
those IDs through its local binding, verifies integrity pins, and sends back
only bounded status and approved public event fields.

## Release check

Run the boundary validator before staging a public change:

```sh
python scripts/check_public_boundary.py
```

It checks the public working tree for nested repositories, private paths,
generated artifacts, raw telemetry, credentials, absolute machine paths, and
direct blackboard dependencies. A clean result is necessary but does not
replace review of the staged file list.

Before publishing a repository that has ever contained private source, also
run:

```sh
python scripts/check_public_boundary.py --history
```

History mode rejects private/generated source paths reachable from local Git
refs and scans inspectable text blobs for selected sensitive patterns. A Git
read failure, binary or non-UTF-8 blob, or blob larger than 8 MiB prevents a
pass; those cases need separate review and a release process capable of
covering them. Pattern scans cannot prove that arbitrary content is safe. A
clean working tree alone is not evidence that old public commits are safe to
expose. Nested Git metadata files, directories, and indexed Git links also
block the working-tree check.

The historical Foundry 0.3.1 OpenAI submission archive is admitted only at
`plugin-candidates/foundry-0.3.1-openai-submission.zip` with SHA-256
`39248edd356484e9a74a5b9a311b4bceeb3dbc53cdf485989dfbf70250767081`.
The admission checks every text member using the existing content rules,
enforces bounded archive size and member count, rejects duplicate or unsafe
member paths, and permits the fixed listing PNG. A changed digest or unknown
archive remains rejected by history inspection. This is not a broad ZIP exception.
