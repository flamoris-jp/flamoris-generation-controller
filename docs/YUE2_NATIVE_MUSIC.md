# YuE2 native ComfyUI music: isolated preparation

Status: parameter contract and unit-test source only, not registered, integrated,
deployed or qualified. Parallel development must not change shared Controller
dispatch, runtime ownership, existing music recipes, or production dependencies.

## Upstream reference

- [Official native YuE2 nodes](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy_extras/nodes_yue2.py),
  inspected blob SHA ad8b39cd9c6350f9f2355543b5a1804e1b6ea564.
- [Official ComfyUI YuE2 guide](https://github.com/Comfy-Org/docs/blob/main/tutorials/audio/yue2/yue2.mdx).
- Native checkpoint loader provides MODEL, CLIP, VAE. Reuse only weights proven
  compatible with that loader; a standalone HF/BF16 installation is not proof of
  native checkpoint compatibility. Model selection comes from the approved
  installed catalog, not arbitrary paths or downloads.

## Independent stage contract

`yue2_native_parameters.py` provides validated stage values, not an executable
graph or a new public operation. The trusted graph supplies node IDs and links.

| Stage | Values |
| --- | --- |
| Request | style, lyrics, score source, mode, optional provided ABC |
| Composition | seed, max_abc_tokens, temperature, top_p, top_k, repetition_penalty, penalty_window |
| Semantic | seed, max_duration, temperature, top_p, top_k, repetition_penalty, cfg_scale |
| Acoustic | seed, steps, cfg, sampler_name, scheduler, denoise |

Use separate seeds for the three stages; limit them to the browser's exact safe
integer range. Random seeds must be resolved once before durable submission.
Generated ABC connects to the semantic node; supplied ABC skips composition;
off mode passes empty ABC, not an unsupported upstream mode enum. Automatic
semantic CFG resolves to 1.0 with score or 1.01 without score, while explicit
overrides remain distinct. The semantic duration output, not the duration ceiling,
must drive EmptyYuE2LatentAudio; batch size initially remains one. Default duration
30 seconds is a deliberate retained product default, not the upstream 360 seconds.
The upstream ceiling of 900 seconds is not an operational guarantee.
Reject values above qualified operator limits rather than silently clamp. Sampler
and scheduler choices require approved installed values. Expose qualified controls
via descriptors; do not send arbitrary node fields, graph IDs, paths or links.

## Follow-on vertical slices

1. Inspect installed native nodes, checkpoint and official exported API graph.
   Pin exact source/model/node identities; test typed port links and native
   acoustic defaults (32 steps, dpm_2, sgm_uniform, CFG 1). Validate operator
   limits and a short real generation separately. Do not assume installed
   nodes or GPU readiness from this document.
2. Add a distinct bounded music declaration and registered graph via the
   shared Controller, preserving existing schema-5 music-generate and its
   historical records. Use installed-node and model approval, immutable recipe
   identity, same admission authority and unknown/no-replay semantics.
3. Define explicit WAV/ABC/metadata result roles and bounded retrieval; verify
   actual save/output nodes and ABC capture before promising artifacts.
   ABC-to-MIDI is symbolic conversion, not isolated instruments.
4. Studio discovers the matched descriptor via authenticated Controller HTTP;
   group all qualified controls into composition/semantic/acoustic sections.
   Preserve ownership, CSRF, request fencing, history, random seed replay
   metadata, result preview/download, and existing native profile until cutover.
5. Separate compose, render-score and transcription/cover profiles after exact
   contracts and owned reference-audio inputs are qualified.
6. Independent optional STEM separation operation for any authorized mix:
   qualify a specific Demucs/RoFormer model, license and installed node
   schema; expose only its actual output roles (e.g. 2/4/6 stems as supported).
   Never label separated audio as native generated stems. Preserve original
   mix, output alignment and immutable ownership. Review bounded audio
   transfer, failure handling, residual leakage and actual listening quality.
7. Match Controller/Studio/facade releases with other ComfyUI work. GPU
   lifecycle remains with GPU Node Manager. No runtime switching, downloads,
   dependency changes, production rollout, deletion or merges in this slice.

## Acceptance

Unit tests exercise pure DTO validation, independent seeds, score routing,
explicit limits and allowlisted sampler/scheduler. These tests do not prove
graph registration, inference, sound quality, installed compatibility, or
browser execution. Follow existing domain/API, multi-user and unknown recovery
tests when wiring the profile. Commit no media; use synthetic fixtures and
external artifact storage. No real-machine receipt belongs in public docs.
