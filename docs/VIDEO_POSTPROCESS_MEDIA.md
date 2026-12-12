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


## Fixed native ComfyUI execution candidate

Two opt-in recipes, video-interpolate (schema 13) and video-upscale (schema
14), share the video.postprocess capability and the existing ComfyUI authority.
Only managed MP4 inputs are accepted; the graph is built internally from
reviewed fixed node interfaces and source geometry. RIFE 4.26 uses 2x, FP32,
one-frame batch, no compile/ensemble. When padding is needed, CPU preprocessing
replicates edges and encodes an RGB lossless H.264 intermediate. The graph crops
and holds the final frame; the Controller checks exact decoded output geometry,
rate and count and copies original AAC. SeedVR2 uses the 3B FP16 DiT, FP16 VAE,
CPU offload and 32-block swap, tiled VAE and batch size 5 with wavelet color
correction. Target dimensions must be proportional. No audio enters inference.

Initial resource limits: at most 96 source frames, 1920x1080-equivalent input
batch pixel budget, 64 MiB per source/intermediate/result and 512 MiB private
source snapshot quota. RIFE's original and padded representations differ.
Private sources are retained for output verification and restart recovery.
The manifest settings FLAMORIS_RIFE_COMFY_MANIFEST and
FLAMORIS_SEEDVR2_COMFY_MANIFEST are explicit operator assertions, not proof of
installed hashes. The reviewed custom-node/model/loader revision and actual
installed node policy must be checked before enabling. Live node metadata is
checked before submission. No model installation, arbitrary graph, new GPU
service, replay, or deployment is performed by this change.

The graph assumes exact ordered native video decoding, RIFE 2N-1 behavior and
SeedVR2 frame ordering; source tests do not qualify the installed models.
Live acceptance includes the RIFE checkpoint loader fix, 1080p padded path,
audio packet equality and qualitative SeedVR2 spatial/temporal fidelity.


Native LoadVideo may advertise a static single-select video-upload COMBO with no
current file choices. The fixed postprocess validator accepts this empty selector
because managed video copies are staged after metadata validation. This exception
is confined to the fixed LoadVideo input; remote, dynamic or multiselect choices
and empty model selectors are not enabled.
