# Native ComfyUI YuE2 music

The opt-in `music-compose` and `music-native-generate` recipes use schema 15.
The `comfyui-music` provider runs them through the shared Controller JobStore.
Irodori, SheetSage2, LTX, SeedVR2, RIFE and SeedVC keep their existing identities.

## Standalone migration

The previous `music-generate` recipe (schema 5) and its standalone HTTP provider
are retired. The old endpoint and output directory variables cannot enable
music. Configure the profile below explicitly. Keep saved recipe IDs and
materialized archives. A schema-5 recipe cannot be submitted or implicitly
converted to a schema-15 request. Reconcile unfinished work before upgrading.
An unresolved old reservation keeps new submissions blocked without polling
or replay. See [storage and migration](STORAGE.md).

## Operator configuration and immutable identity

`FLAMORIS_YUE2_COMFY_CONFIG` selects a bounded private JSON configuration. It is
unset by default. Example values below are synthetic and not runnable approvals:

```json
{
  "source_revision": "c21722a1c0b596629d055ac5f55490f42859ecdb",
  "checkpoint": "approved-yue2.safetensors",
  "checkpoint_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "node_manifest": "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
  "max_duration": 120.0,
  "max_steps": 64,
  "samplers": ["dpm_2"],
  "schedulers": ["sgm_uniform"]
}
```

The exact supported operator-declared upstream source revisions are:

- `c21722a1c0b596629d055ac5f55490f42859ecdb` (existing contract)
- `c194dd00cd42aa18d9dbf27d977bf6b85d9ea565` (additional contract)

Other revisions, abbreviations and case variants are rejected. The descriptor
reports the configured revision, and the complete configuration (including that
revision and the manifest) remains part of the immutable profile digest. The
operator must independently verify the checked-out upstream revision; a config
value and a successful node check do not attest the installed source tree.

The checkpoint must be a unique ordinary `checkpoint` catalog entry. Its exact
bytes are hashed without deserializing weights before POST. The canonical node
manifest covers bounded `/object_info` input/output definitions for all nine
reviewed classes, including composition-only/off routes. Operator node approval
must additionally include CheckpointLoaderSimple, YuE2GenerateABC,
YuE2GenerateMusic, EmptyYuE2LatentAudio, ConditioningZeroOut, KSampler,
VAEDecodeAudio, SaveAudio and PreviewAny. A standalone BF16/HF installation is
not proof that a native checkpoint is compatible. No downloads or runtime
activation are performed. Changing the configuration digest invalidates saved
native recipes; active receipts must be reconciled with the previous authority.

Topology follows [upstream YuE2 nodes](https://github.com/Comfy-Org/ComfyUI/blob/c21722a1c0b596629d055ac5f55490f42859ecdb/comfy_extras/nodes_yue2.py)
and [PreviewAny](https://github.com/Comfy-Org/ComfyUI/blob/c21722a1c0b596629d055ac5f55490f42859ecdb/comfy_extras/nodes_preview_any.py),
plus the official Text to Music template. The native YuE2 and PreviewAny node
source blobs agree at both supported revisions, but the underlying model and
runtime code differ. Review the exact installed implementation and complete
local GPU acceptance separately. Live installed specs and checkpoint
identity are rechecked before submission; fixture agreement is not installation
evidence. When changing revisions, review the live node definitions and
checkpoint identity before explicitly approving a new private configuration.
Do not automatically refresh a mismatched manifest or rewrite recipes/receipts.
Preflight rejection exposes only the bounded stage (recipe, node_approval,
node_specification, node_interface, node_manifest, checkpoint or queue).

## Independent stages and outputs

| Operation/stage | Source contract |
| --- | --- |
| Compose ABC | Checkpoint + ABC generator + bounded PreviewAny; no semantic/acoustic nodes |
| Generate with planned score | Composition ABC feeds semantic conditioning, then latent sampling/audio decoding |
| Generate with edited score | Exact provided ABC; composition node omitted |
| Generate without score | Empty ABC; composition and score output omitted |
| Semantic/acoustic settings | Separate seeds and controls; semantic seconds output drives latent duration |

All 25 leaf parameters are exposed to the dedicated Studio controls. Separate
composition, semantic and acoustic seeds are explicit integers up to `2**53-1`.
The request validator rejects unknown fields, nonfinite values, controls outside
qualified operator limits and unsupported text. Nullable semantic CFG means
automatic 1.0 with score or 1.01 without; explicit zero remains distinct.
`music_score.py` retains exact UTF-8 score hashes and edit-parent links. Text and
external-directive checks are bounded input validation, not a complete ABC parser.

Composition returns ABC and request metadata. Scored generation returns WAV,
ABC and metadata; off-mode generation returns WAV and metadata. Preview text,
node IDs, role sets and provider filenames are checked against the fixed graph.
Native SaveAudio's FLAC is bounded-decoded to stereo 48 kHz PCM16 WAV; channel,
rate and actual semantic duration are checked. Original native duration and
request/profile/score hash metadata are retained. These checks certify neither
musical quality nor vocal similarity. Metadata is not an acoustic conditioning
cache and does not promise standalone acoustic replay.

## Admission, recovery and retrieval

Both internal HTTP and existing external MCP `workflows.build` / `jobs.*` use
one Controller reservation. Journal before POST, never retry ambiguous acceptance,
restore acknowledged provider receipts after restart, and release only on a
confirmed terminal outcome. Queue disappearance does not prove cancellation.
Targeted running interruption requires the existing operator opt-in. The adapter
uses the existing ComfyUI client and does not own another GPU lifecycle.

Artifacts are retained under ordinary owned job storage, hashed and immutable on
retry. Bounded asset streaming/transfer publishes the declared WAV/ABC/metadata
roles. No raw provider path or original media bytes are embedded in public docs.
Default-disabled configuration does not change old recipes or production data.
Rollback must preserve unresolved native reservations and their original binary
until reconciled; an older schema reader cannot reinterpret schema 15.

## Combined source validation and remaining acceptance

The full Controller suite includes the native pipeline, compose/provided/off
routes, checkpoint/node mismatch rejection, restart/unknown/no-replay, asset
transfer, and the existing LTX/SeedVR2/RIFE/SeedVC tests. A five-family test starts
with each family in turn and confirms the same admission fence rejects all other
submissions. Studio also tests the authenticated Controller HTTP path, dedicated
editor, ownership/CSRF/request replay and declared output roles.

MIDI conversion, native SheetSage2 linkage, standalone acoustic replay and
Demucs/RoFormer separation remain separate implementations. Future HeartMuLa and
ACE-Step providers must publish their own qualified capabilities rather than
claim YuE2 stage/ABC compatibility. Their absence is not papered over with a
speculative generic registry.

Before joint rollout, qualify exact installed nodes/model/ROCm resources, run
short real jobs for all five families, inspect hashes/geometry/frame rate/audio
preservation, listen/view quality, and exercise Studio inputs/Assets reuse and
cross-account denial. Software CI is not real GPU or browser acceptance. Merging,
releasing and production configuration changes require their separate instruction.

Source validation receipt: 705 Controller tests pass, including the five-family
admission matrix and bounded native music output/recovery tests. Ruff lint/format
and source/package builds pass. This is synthetic source evidence only.
