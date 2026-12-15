# flamoris-generation-controller 2.0.0

**Breaking change.** The standalone YuE2 HTTP provider, `music-generate` template,
schema-5 execution and secondary output publisher have been removed. Integrations
using the old Python modules, settings or template must migrate before upgrading.

Use the [ComfyUI music profile](https://github.com/flamoris-jp/flamoris-generation-controller/blob/v2.0.0/docs/YUE2_NATIVE_MUSIC.md)
for `music-compose` and `music-native-generate` (schema 15). SheetSage2 transcription
remains independent. No model, node or runtime is enabled by the package.

Before upgrading, settle outstanding jobs and retrieve any provider-only outputs
with the previous compatible version. Preserve stored files and journals.
Retired recipe IDs stay visible and materialized archives remain readable.
Unresolved legacy work continues to reserve capacity without replay. The package
does not convert old recipes or delete their media.

The wheel and source distribution are accompanied by SHA256SUMS.

<details>
<summary>Historical release notes through 1.6.1</summary>

# flamoris-generation-controller 1.6.1

Fix fixed SeedVR2/RIFE preflight when native LoadVideo has an empty upload selector before the Controller copies the managed video. Accept only the static single-select video-upload contract; remote, dynamic and multiselect widgets remain rejected. Image declarations and model choices keep their existing checks.

Synthetic tests cover both fixed profiles, rejection cases, metadata immutability and shared-job completion/unknown restart behavior. No model installation, policy changes or live GPU qualification is performed by this patch.

# flamoris-generation-controller 1.6.0

Adds opt-in native ComfyUI YuE2 composition and music generation alongside LTX-Video, SeedVR2, RIFE and SeedVC. Schema-15 recipes expose 25 validated parameters, independent stage seeds and provided/edited or absent ABC. Fixed graphs, pinned operator node/checkpoint identities, bounded ABC/WAV/metadata assets and existing single-authority restart/unknown/no-replay protections are retained. Existing schema-5 YuE2 stays available.

Source integration includes the five-family shared-admission test matrix. Native mode is disabled until explicit operator configuration/approval. This release does not install models, change GPU runtimes, alter production settings or certify real GPU/audio/browser acceptance.

# flamoris-generation-controller 1.5.0

Adds opt-in LTX-Video I2V, RIFE 4.26, SeedVR2 and SeedVC ComfyUI profiles. Managed MP4 inputs, verified output geometry and audio preservation, shared job authority and restart recovery. Operator model and node approval and live GPU acceptance remain separate.

# flamoris-generation-controller 1.4.1

Optional Speech speaker guidance overrides. Recipes accept finite Speaker CFG (`cfg_scale_speaker`, 0–10) and KV Scale (`speaker_kv_scale`, greater than 0 and at most 10). Both the resident HTTP and pinned CLI adapters forward explicit values. Omitted/null values retain the prior wire shape and provider defaults. Existing recipes, references and unknown/no-replay behavior are preserved.

# 1.4.0 — bounded Real-ESRGAN image enlargement

Adds the upscale_model catalog kind, reviewed weight hashes and a five-node
single-image declared slice with bounded native intermediates and verified PNG
results. Existing schema-10 recipes, metadata schema 3, shared admission and
unknown/no-replay are retained. Verified output survives restart before retrieval.
No automatic model installation, node permission change or GPU qualification.
See docs/IMAGE_UPSCALE.md for matched rollout and separate visual acceptance.

# flamoris-generation-controller 1.3.0

Add an optional bounded silent MiniMax H3 I2V/FLF2V profile with declaration version 3, explicit 17k+5 frames at 24 FPS, one native sampling path and native VAEDecode. Preserve Wan definitions, shared job/input authority, verified MP4 delivery and unknown/no-replay. Operator-installed models, reviewed node policy and real GPU qualification remain separate. See [H3](../docs/MINIMAX_H3.md).

# flamoris-generation-controller 1.2.1

Fix native SaveVideo V3 registration observed in the operator preflight. Accept only installed MP4/H.264 branches using constant flat API keys `format` and `format.codec`; reject additional dynamic inputs and preserve legacy graph identities. Managed inputs, job authority, output verification and unknown/no-replay remain unchanged. Native metadata and synthetic transport tests do not prove AnimeGen GPU success. See [video contract](../docs/VIDEO.md).

# flamoris-generation-controller 1.2.0

Add bounded Wan I2V/FLF2V declarations through the existing ComfyUI provider, managed inputs, jobs and assets. MP4 output bytes are decoded and compared to the effective recipe before retrieval. See [video contract and pending real-machine acceptance](../docs/VIDEO.md). No production graph is bundled; no live AnimeGen success, rollout or model compatibility is claimed.

# flamoris-generation-controller 1.1.1

Fix declarative graph registration for ComfyUI V3 static COMBO widgets, including the Qwen reference method. Preserve installed choice validation, saved definition identity and existing legacy choices. Dynamic/remote/multiselect COMBO widgets remain unsupported. No schema, external tool, storage or ownership changes.

</details>
