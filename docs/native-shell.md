# Native Foundry shell

The native shell is a small local presentation layer for Canopy Foundry. It
does not replace the native execution planner and it is not a Hub client.

## Build

The shell is enabled by default.

    cmake -S . -B build -DIDA_NATIVE_ENABLE_CUDA=OFF -DIDA_NATIVE_ENABLE_AMD=ON
    cmake --build build --target foundry_shell

Windows builds use the Win32/GDI backend and do not require a web runtime.
Linux builds use X11 when the development headers and library are discoverable:

    sudo apt install libx11-dev
    cmake -S . -B build -DCANOPY_FOUNDRY_ENABLE_X11_SHELL=ON
    cmake --build build --target foundry_shell

If X11 is unavailable, the target still builds a diagnostic shell binary that
supports --check and --headless but intentionally refuses to pretend that a
native window backend exists. Wayland-native presentation is a follow-up
backend, not an implicit X11 claim.

## Run

The native shell exposes the same local presentation contract on Windows and
Linux, but the build command depends on the platform.

### Windows / Win32-GDI

From PowerShell at the repository root:

    cmake -S . -B build -DIDA_NATIVE_ENABLE_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
    cmake --build build --target foundry_shell --config Release

For Visual Studio or Ninja Multi-Config, run:

    .\bin\Release\foundry_shell.exe --check
    .\bin\Release\foundry_shell.exe --document path\to\request.json
    .\bin\Release\foundry_shell.exe --simulate

For a single-configuration generator such as Ninja, use
`.\bin\foundry_shell.exe` instead. CMake uses a local `nlohmann_json` 3.11
package if available; otherwise configuration fetches the pinned 3.11.3 source
into the build tree. Provision it locally before configuring for an offline build.

The Windows backend is implemented with Win32/GDI. It does not require X11,
a browser runtime, or a web server.

### Linux / X11

Install the development package and enable the X11 backend:

    sudo apt install libx11-dev
    cmake -S . -B build -DCANOPY_FOUNDRY_ENABLE_X11_SHELL=ON
    cmake --build build --target foundry_shell
    ./bin/foundry_shell --check
    ./bin/foundry_shell --document path/to/request.json
    ./bin/foundry_shell --simulate

The Linux backend requires discoverable X11 headers and libraries. Without
them, the repository still builds a diagnostic/headless shell when possible,
but it deliberately does not pretend to provide a native window.

### Shared commands and controls

From the repository root, the platform-specific commands above support:

    bin/foundry_shell --document path/to/request-or-receipt.json

Useful diagnostics:

    bin/foundry_shell --check
    bin/foundry_shell --headless --document path/to/request.json

The shell can inspect request, plan, capability, and receipt-shaped JSON. It
does not verify a receipt, mutate a checkpoint, or expose a network endpoint.
Only the explicit **Run next job** button launches the worker (see below). The frontend directory is installed beside
the binary as a static asset so the shell can verify its local presentation
surface without depending on a browser service.

Windows Run, Refresh status and Cancel can explicitly route to the
[optional retained local owner](local-owner.md) through
`CANOPY_FOUNDRY_OWNER_ENDPOINT`. The owner is an opt-in build candidate and
retains the trainer handles and artifacts; the shell never owns a trainer
directly. No endpoint is inferred from a selected document or Hub request.

**Run next job** (Plan view) runs the worker once, exactly as
`foundry run-next-hub-job` does; the selected local request is not used. The
shell stays responsive while the worker runs and shows its final status.
Closing the shell while a job runs asks first, because closing stops the worker.

The keyboard controls are shared by both native backends:

- `S` starts or restarts the execution theater.
- `P` or `Space` pauses/resumes it.
- `R` resets it.
- `1`–`5` select the existing inspection views.

The walkthrough displays READY, RUNNING, PAUSED, or COMPLETE as text. These
labels describe the simulation only; they are not training or runtime states.

The simulation is intentionally synthetic on Windows and Linux. It is an
instructional visualization of request, plan, route, execute, and checkpoint
stages; it is not a training run, checkpoint, Hub job, or execution receipt.

## IDA presentation atlas

`frontend/assets/ida-cli-sprite.json` is a generated, terminal-ready atlas
containing the IDA and multi-pose WALK sets used by the Ask IDA CLI's local
opening. The native shell prefers WALK and holds each selected pose for six
animation ticks. The bundled presentation sequence uses its idle and walk
poses, preserving the run and dash frames for other uses; older atlases without
the sequence play all their frames. A reduced atlas can fall back to IDA.
Windows and X11 restore the terminal-cell aspect ratio while fitting the same
quadrant masks and palette through their native
painting APIs; no terminal, WebView, image library, model runtime, or network
connection is required.

The optional native RGBA pose retains 256 x 256 full-colour pixels and alpha
independently of terminal quadrant compression. The source is a newly generated
1254 x 1254 interpretation of the established IDA reference, reduced to 256 x
256; the original sheet's 50 x 58 cells remain available in the terminal atlas.
One idle pose uses subtle movement rather than alternating dissimilar source
actions. The native card fits the window and the original atlas is the fallback.

The atlas is presentation-only. The shell deliberately does not use its frame
state to infer model availability, execution progress, receipt validity, or Hub
authority. A missing or malformed atlas leaves the shell usable and reports the
missing presentation asset through `--check` rather than claiming runtime
capability.

## Execution theater

Launch the deterministic local simulation with:

    bin/foundry_shell --simulate

The theater walks a toy MoE-shaped workload through `REQUESTED`, `RESOLVED`,
`ACCEPTED`, `ROUTING`, `EXECUTING`, `CHECKPOINTING`, and `PERSISTED`. It draws
synthetic route loads, token movement, layer selection, and memory pressure so
the architecture is understandable before a real backend is involved.

Controls:

- `S` starts or restarts the simulation.
- `P` or `Space` pauses/resumes it.
- `R` resets it.
- `1`–`5` retain the existing inspection views; the simulation is also
  available from the Playground row and the Overview button.

Every theater value is generated locally and labeled as synthetic. The theater
does not allocate a model, launch training, create a checkpoint, contact the
Hub, or upgrade a displayed stage into execution evidence.
