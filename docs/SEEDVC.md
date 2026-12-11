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

## ComfyUI integration

The selected implementation is the existing ComfyUI runtime, not the proposed
standalone HTTP service. This source candidate uses an immutable built-in
four-node graph: two LoadAudio inputs, SeedVCRun and native SaveAudio (FLAC).
The Controller owns input leases, copies, job submission and output verification.
The provider output is decoded to bounded mono PCM16 WAV without changing rate.

The reviewed interface is [ComfyUI_Seed-VC](https://github.com/billwuhao/ComfyUI_Seed-VC/tree/02c0cb8b05121dd9e391b4287c8e28e0eb4e79a4)
and the pinned native audio nodes from ComfyUI revision
c194dd00cd42aa18d9dbf27d977bf6b85d9ea565. The node's speed argument is actually
the length multiplier; F0 conditioning selects the singing profile. Automatic
F0 adjustment defaults to off. Model unload is fixed to true.

Enable only after an operator verifies the installed code and dependency/model
manifest, offline execution, model licenses, temp-file cleanup, GPU memory and
ROCm compatibility. Set the manifest digest via FLAMORIS_SEEDVC_COMFY_MANIFEST
and explicitly approve LoadAudio, SeedVCRun and SaveAudio in the existing node
policy. The digest is an operator assertion and receipt pin, not a remotely
verified model hash. The upstream node loads both models at initialization and
creates temporary WAV files; a reviewed cleanup and memory policy is required
before production enablement. No automatic installation or download occurs.

The source contract uses the same ComfyUI queue and reservation for
audio.voice.convert. Source tests are not an installed-runtime or quality
attestation. Studio editor, packaging, operator installation and GPU acceptance
remain separate. No additional daemon or GPU runtime is introduced.
