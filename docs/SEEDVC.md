# SeedVC initial bounded conversion contract (#41)

Source-only preparation against the upstream v1
[inference.py](https://github.com/Plachtaa/seed-vc/blob/51383efd921027683c89e5348211d93ff12ac2a8/inference.py).
This is not the v2 pipeline and does not claim a registered provider.
The installed revision, checkpoints, configs and dependency caches require
separate operator verification.

- Two required immutable managed WAV identifiers (source and reference).
  Existing PCM16 validation and 8 MiB bounds apply. Source 0.5–30 seconds;
  reference 1–25 seconds to avoid upstream's silent reference truncation.
- Speech uses the 22.05 kHz non-F0 model; singing uses the 44.1 kHz F0 model.
  Singing defaults preserve source pitch and length; automatic F0 shift off.
- Initial scalar bounds: 1–100 diffusion steps, length 0.75–1.25, CFG 0–1,
  semitone shift -12..12 (singing only). These are proposed Controller
  resource limits, not universal upstream bounds.
- Verify mono PCM16 output, profile rate, and duration against requested
  length. Technical success is not a voice similarity or pitch-quality claim.

The CLI option builder contains no file paths. A later adapter must resolve
both inputs through the existing reservation/lease, stage privately, pin
approved checkpoint/config and all auxiliary models, enforce offline operation
(no implicit Hub downloads), bounded subprocess or resident service lifecycle,
recovery, cancellation and output verification. GPU admission belongs to the
GPU Node Manager. No provider, workflow descriptor, Studio editor or runtime
switch is introduced in this slice. No voice recording or weights are committed.


## Opt-in Controller HTTP adapter

The Controller now has a native schema-12 recipe `voice-convert` and
capability `audio.voice.convert` when `FLAMORIS_SEEDVC_CONFIG` points to
an operator-owned configuration. The separate service is not included or
deployed by this change. It must be implemented and registered with the GPU
Node Manager before live use. It must own GPU admission, enforce its execution
deadline and offline model manifest, and persist identities across restart.

Configuration requires an HTTP origin, service credential, pinned upstream
revision and separate speech/singing model digests. Fixed authenticated routes:

- GET /health: exact ready/profile/revision/model identity receipt.
- POST /v1/conversions: multipart request JSON with execution ID, model pin,
  bounded deadline, scalar parameters and input hashes, plus two WAV parts.
  Exact 202 accepted receipt or 422 explicitly rejected receipt.
- GET /v1/conversions/{execution_id}: exact identity, model revision and state.
- POST /v1/conversions/{execution_id}/cancel: scoped state observation.
- GET /v1/conversions/{execution_id}/result: bounded WAV.

The Controller records the request before POST, uses its job ID as the service
execution identity, and never repeats a lost acceptance. Confirmed execution
IDs can be observed after Controller restart; missing history stays unknown.
Only validated WAV bytes are published with a digest. The service must keep
terminal state immutable, enforce one accepted identity per request, prevent
unowned access and verify the input hashes. Synthetic service tests are not
evidence of actual SeedVC runtime, speech or singing quality. Studio editor,
matched packaging, runtime service implementation and live acceptance remain.
