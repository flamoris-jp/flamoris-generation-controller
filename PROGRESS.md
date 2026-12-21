# LoRA continuation, 2.8.0

Signed callers with registration permission can explicitly publish a parent alias and continue the same checkpoint and rank. See [procedure](docs/LORA_TRAINING.md#continuing-from-registered-weights). Synthetic coverage and installed-node acceptance are separate.

# LoRA training resolution, 2.7.0

[Generation MCP #122](https://github.com/flamoris-jp/flamoris-generation-mcp/issues/122)
extends the bounded profile to 768 and 1024 px. See the
[comparison procedure](docs/LORA_TRAINING.md#training-resolution).
Device capacity and image quality require separate evaluation.

# LoRA training limits, 2.6.0

[Generation MCP #117](https://github.com/flamoris-jp/flamoris-generation-mcp/issues/117)
expands the existing opt-in profile. See [limits and staged acceptance](docs/LORA_TRAINING.md#extended-profile-in-260).
Synthetic coverage is separate from device qualification.

# Speech speaker guidance — 2026-12-10

Optional Speech speaker guidance overrides. Recipes accept finite Speaker CFG (`cfg_scale_speaker`, 0–10) and KV Scale (`speaker_kv_scale`, greater than 0 and at most 10). Both the resident HTTP and pinned CLI adapters forward explicit values. Omitted/null values retain the prior wire shape and provider defaults. Existing recipes, references and unknown/no-replay behavior are preserved.

Tracking: [Studio #111](https://github.com/flamoris-jp/flamoris-studio/issues/111). Source/PR preparation only; publication and live acceptance remain separate.

# Generation Controller source progress

This page records implementation and source/CI checkpoints. Environment-specific
versions, runtime states, accounts, JOBs, media reviews and deployment backups
are maintained in private operating documentation.

## Implemented source

| Version / contract | Implementation and tests |
| --- | --- |
| 1.4.0 | Ordinary upscale_model catalog and reviewed SHA-256/native-scale approvals; bounded single-image declaration v1 / recipe 10; managed RGB input, exact aspect/size budgets, verified PNG publication and durable result receipts |
| 1.3.0 | Optional silent MiniMax H3 declaration v3/profile, separate from Wan identities; synthetic provider and output-contract tests |
| 1.2.1 | Native SaveVideo V3 MP4/H.264 branch with flat API keys, legacy graph identity retained |
| 1.2.0 | Wan I2V/FLF2V declaration v2, schema-11 recipes, clip budgets and full decoded MP4 validation |
| 1.1.1 | Static single-choice COMBO/options support; dynamic, remote and multiselect widgets reject |
| 1.1.0 | Installed-node declarative image contracts, explicit widget bindings/constants, operator node policy and immutable schema-10 recipes |
| 1.0.7 | Omitted/null speech duration is automatic; explicit numeric recipes retain fixed duration and existing output/time limits |
| 1.0.6 | Resident HTTP request timeout defaults to 900 seconds and is configurable to 1800; existing explicit settings remain unchanged. Exact-identity offline reconciliation preserves evidence before releasing a settled reservation |
| 1.0.4 | Optional resident Irodori HTTP adapter, loaded-model discovery, bounded request/WAV validation, conservative cancellation and unknown handling |
| 1.0.2 | Internal-only provenance-bound external-job discovery and bounded recent metadata index |
| Controller #13/#14 | Bounded IPAdapter/ControlNet reference profiles, schema 8 and existing schema-7 compatibility |

These are software capabilities, not an installed-model inventory or a quality
report. See [image enlargement](docs/IMAGE_UPSCALE.md), [video](docs/VIDEO.md),
[declarations](docs/DECLARED_COMFY.md) and [resident speech](docs/IRODORI_HTTP.md).

## Historical CI checkpoints

- [CI 37765917211](https://github.com/flamoris-jp/flamoris-generation-controller/actions/runs/37765917211): 295 tests on Python 3.11/3.12, lint/packaging and installed core without MCP/HTTP at the Updater adoption checkpoint.
- Linked discovery source acceptance (Controller #17): 313 tests plus Python 3.11/3.12 CI, lint/format and installed core.
- Declarative image source candidate: 419 tests plus package/lint checks with fake providers and synthetic node contracts.
- Wan video source candidate: 454 tests, including 23 video cases, plus lint and wheel/sdist checks using synthetic metadata and temporary encoded media.
- H3 source candidate: 482 tests plus lint with synthetic provider/output contracts.

Counts belong to those historical source checkpoints; current CI is attached to
the exact reviewed PR head. No normal CI run loads private model weights, uses
production media or establishes a deployment's runtime state or visual quality.

## Ownership and compatibility

Generation MCP embeds this MCP-free library and hosts one Controller shared by
external MCP and authenticated internal HTTP. Preserve retained schemas and
storage, immutable inputs, leases, scoped cancellation, lifetime ownership and
unknown/no-replay. Source acceptance is separate from publication and deployment;
configuration names and generic validation procedures belong in this repository,
while actual configuration values and operational results do not.
