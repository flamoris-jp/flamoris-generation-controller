# YuE2 native ComfyUI music: isolated preparation

Status: isolated parameter, graph-fragment and control-descriptor source; not
registered, integrated, deployed or qualified. Parallel development must not change shared Controller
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

## Parallel source slice: graph and editor controls

`yue2_native_graph.py` now constructs **graph fragments**, with no output-node
attachment, registration, network calls, downloads or execution. Node topology
was reviewed against ComfyUI source revision
`c21722a1c0b596629d055ac5f55490f42859ecdb` and the official
[Text to Music template](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/audio_yue2_text2music.json).
The topology tests use synthetic typed ports, not installed-node evidence.

- `compose` contains checkpoint loading and ABC generation only. Unused semantic
  and acoustic budgets do not prevent composition.
- `generate` supports generated, provided/edited and absent ABC; the provided/off
  paths omit the composition node. Conditioning drives sampling and the semantic
  seconds output drives latent duration. The three seeds remain independent.
- Checkpoint membership and operator limits/approved samplers are explicit trusted
  inputs. The module cannot authorize a model or a caller by itself.
- The fragment exposes internal ABC/audio ports only. A matched adapter must
  qualify save/capture nodes, media format, owned outputs, bounded transfers and
  manifests before advertising downloadable WAV/ABC artifacts. Existing generic
  image declarations must not be repurposed to register this audio fragment.

`yue2_native_descriptor.py` describes all **25 leaf parameters** for a dedicated
Studio editor, grouped by request/composition/semantic/acoustic. It preserves
nullable automatic guidance, explicit zero, conditional score controls, bounded
text, browser-safe seeds and operator ceilings. The preparation descriptor is
explicitly `submittable: false`; it is not added to workflow discovery.
`music_score.py` supplies provider-neutral immutable ABC revisions with exact
UTF-8 content hashes and edit-parent links. Revisions contain text, not paths or
an ownership grant. Bounds/directive checks are not a complete ABC syntax parser.

The companion Studio source component is isolated from existing Music/Video/
Speech routes and shared gateway code. It does not submit, store a private draft
or enable a profile. Match its synthetic control fixture to this descriptor;
retain Studio-side validation of future untrusted discovery responses.

## Music operation boundaries and remaining implementation

| Creative operation | Source status / next integration gate |
| --- | --- |
| Compose ABC | Pure composition fragment; qualify ABC output capture and the normal owned recipe/job route |
| Edit and regenerate | Immutable score revision and provided-ABC generation fragment; connect owned draft/history and score download |
| Generate music | Pure semantic + acoustic graph; add a distinct retained declaration/adapter without changing schema 5 |
| Audio synthesis controls | Independent acoustic seed/steps/CFG/sampler/scheduler/denoise; standalone acoustic rerender still needs immutable retained conditioning and its exact upstream contract |
| ABC to MIDI | Separate symbolic conversion; converter/ABC dialect, license, bounds and error handling remain to be qualified; no fabricated MIDI conversion adapter |
| SheetSage2 transcription | Existing schema-6 provider remains unchanged; connect its authorized ABC output through an owned text snapshot, not a raw provider path |
| Demucs / RoFormer separation | Separate operation consuming an owned immutable mix; qualify exact model/node/license and supported stem roles, preserve mix and aligned output length |
| HeartMuLa / ACE-Step | Future music providers may publish their own qualified descriptors and stage capabilities; never assume YuE2 ABC/stage support or enable via a provider name alone |

Composition, generation and separation remain independent **creative operations**,
not separate GPU authorities. Every future adapter must use the existing single
Controller reservation, owned inputs, unknown/no-replay behavior and explicit
output roles. Audio synthesis here means YuE2's acoustic stage; it does not alter
Speech or the concurrent SeedVC work. No orchestration engine, speculative generic
provider registry or parallel lifecycle owner is introduced.

Validation for this slice: full Controller suite, Ruff lint/format, package build
and installed core imports without MCP/HTTP. These source checks do not establish
browser submission, installed node/checkpoint compatibility or real audio quality.
