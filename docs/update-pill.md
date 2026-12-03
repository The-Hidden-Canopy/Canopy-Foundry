# Native shell update pill

The Win32 and X11 header can show a compact **Update available** pill. It
is hidden unless the host has admitted fresh publisher-approved, published
release metadata for the exact installed Canopy-Foundry product, platform
and stable channel, and the numeric release version exceeds the installed
numeric version. Validity is rechecked while painting, during periodic UI
refresh and on a click; stale/unknown/withdrawn/candidate metadata does not
display or activate anything.

A release packaging job must supply `CANOPY_FOUNDRY_APP_VERSION` only when it
knows the actual installed package version. Source/dev builds leave it
empty. The standalone shell has no authenticated release-status transport,
so it leaves `ShellState.verified_release` absent. Loaded JSON documents,
CLI flags, simulation and training services cannot create an update offer.
A future trusted in-process publisher verifier may supply the typed
`VerifiedReleaseStatus`, with a verified timestamp no more than 24 hours old
and not in the future. This app-side type is not a cryptographic verifier
or a claim that transport exists. It is a projection of an already verified
host decision.

The visible pill opens only
[the canonical Foundry downloads page](https://thehiddencanopy.com/downloads.html#canopy-foundry)
in the user's default browser after an explicit click. It never downloads,
installs, executes, or modifies models. There is no network polling or
startup action. The static browser inspection console has no installed build
identity and is not treated as an installed package.

The pure `foundry_update_pill_test` exercises version ordering, exact identity,
approval state, freshness, unknown version, and the constant route.
