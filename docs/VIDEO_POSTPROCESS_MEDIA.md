# Initial video postprocessing media primitives (#37)

These pure frame utilities do not expose a new generation capability or job.
They implement bounded constant-frame-rate geometry and deterministic border
handling for later managed video adapters. Initial limits are 10 seconds,
1920 per side and 1920×1080 total pixels, even dimensions, integer FPS up to
48 and 480 frames. These do not change existing video generation limits.

RIFE 4.26 initial 2× path: source FPS at most 24; pad right/bottom to multiples
of 64 by replicating edge pixels. Require exactly 2N-1 provider frames in
verified order. Crop back, hold the final frame once, and encode 2N at 2× FPS.
For example 96 at 24 FPS becomes 191 provider frames, then 192 at 48 FPS, both
four seconds. SeedVR2 initial proportional enlargement validates exact geometry,
unchanged FPS and frame count. Frame count and dimensions do not attest quality.

Callers must still implement owner-scoped managed video inputs, bounded decoded
metadata, resource admission, exact provider model and node policies, provider
job reconciliation, audio stream preservation and verified private output
publication. Partial iterators must never be published as successful assets.
No provider calls, model downloads, runtime switch or GUI support in this slice.


## Managed video intake (source slice)

Controller now recognizes MP4 as a managed input through the existing upload
and asset snapshot contracts. Uploads retain the existing 8 MiB per-file
limit; generated snapshots retain the 64 MiB input limit. Decode verifies
bounded CFR H.264 and optionally one AAC mono/stereo stream, exact frame grid,
geometry and aligned decoded duration. Existing image/audio role constraints
remain unchanged. Stored bytes and identity are verified before publication;
the existing cancellation fence covers the decoder. This does not activate a
video-consuming provider, expose Studio video upload UI or implement audio remux.
Matched MCP schema/catalog and browser integration are separate work.


## AAC preservation primitive

A pure bounded remux utility accepts a validated source MP4 and a silent,
validated processed MP4 of exactly the same rational duration. AAC is
packet-copied, not encoded again. The result is decoded and its audio packet
payload hashes and rational timing are compared against the source before
returning bytes. Unsupported timing/container cases fail rather than silently
changing audio. This is not yet connected to the provider/job publication path.
