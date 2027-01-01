# FLAMORIS Generation Controller

Version 2.10.1 extends [native YuE2 music](docs/YUE2_NATIVE_MUSIC.md) to a second explicit upstream ComfyUI source revision and preserves per-submission node and checkpoint approval.

Version 2.10.0 [Studio training](docs/STUDIO_TRAINING.md) adds internal, operator-granted image LoRA, SheetSage2 batches, experimental YuE2 composer LoRA, adapted ABC generation and optional singing and acoustic training.

Version 2.9.0 accepts one optional catalog LoRA in [prepared-map txt2img](docs/REFERENCE_IMAGES.md#optional-lora-for-a-control-map).

Version 2.8.0 adds [LoRA continuation](docs/LORA_TRAINING.md#continuing-from-registered-weights) from a verified parent with separate additional and cumulative steps. Fresh training remains the default.

Version 2.7.0 adds 768 and 1024 px [LoRA training](docs/LORA_TRAINING.md#training-resolution). The default stays 256 px. Both previews stay 512 px.

Version 2.6.0 expands [LoRA training](docs/LORA_TRAINING.md) to 32 sources, 32 crops total, 256 or 512 px and up to 480 steps. Existing defaults are unchanged.

Version 2.5.0 adds [operator-authorized LoRA listing and registration](docs/LORA_TRAINING.md#opt-in-registration-250). Disabled by default.

Version 2.4.0 supports [one to four LoRA training sheets](docs/LORA_TRAINING.md) per job with independent captioned crops.

Version 2.3.0 adds [optional LoRA sheet training](docs/LORA_TRAINING.md) through the existing Generation MCP tools.

Version 2.2.5 adds [opt-in Google image and video workflows](docs/NANO_BANANA.md). Each route supports unlimited or capped usage. Default configuration does not send media to Google.

**2.0.0 removes standalone YuE2 execution.** Review the [migration steps](docs/YUE2_NATIVE_MUSIC.md#standalone-migration) before upgrading. ComfyUI composition and music generation keep their schema-15 templates.

Version 1.6.0 adds [native ComfyUI YuE2 composition and music](docs/YUE2_NATIVE_MUSIC.md), alongside the existing LTX/SeedVR2/RIFE/SeedVC profiles. Native YuE2 remains opt-in; operator model/node approval and real GPU/browser acceptance are separate.

Controller 1.4.0 adds [bounded Real-ESRGAN single-image enlargement](docs/IMAGE_UPSCALE.md)
through the existing declared image contract and ordinary `upscale_model` catalog.
Operator node/weight approval and shared managed inputs are required. Source
support is separate from installed registration, GPU execution and visual quality.

Controller #26 adds [declarative image ComfyWorkFlow registration](docs/DECLARED_COMFY.md) with installed-node validation and descriptor-driven Studio Image controls. Prepared source target: Controller / Generation MCP / Studio 1.1.0 plus the matched Hub catalog; live acceptance remains pending.

[Wan video declarations](docs/VIDEO.md) add a `video.generate` source path with separate I2V/FLF2V contracts and verified bounded MP4 transfer. Production AnimeGen graph registration, deployment and GPU acceptance are pending.

Shared bounded generation processing for Studio and the external Generation MCP facade.

**Status: source implementation, 2026-10-05; live cutover pending.** The retained generation domain is now the MCP-free `flamoris_generation_controller` package. [Generation MCP](https://github.com/flamoris-jp/flamoris-generation-mcp) constructs one Controller and exposes its external MCP tools and authenticated internal HTTP API on the same listener. Studio calls the HTTP API directly. See [Controller #1](https://github.com/flamoris-jp/flamoris-generation-controller/issues/1) and [AI #18](https://github.com/flamoris-jp/flamoris-ai/issues/18) for source acceptance.

| Caller | Source path |
| --- | --- |
| Studio backend | Authenticated Controller JSON/binary HTTP API → shared Controller → providers |
| ChatGPT / external MCP | MCP Hub → Generation MCP facade → same Controller → providers |

Controller owns retained recipes, provider adapters and model/capability metadata, jobs/results, managed inputs/uploads/staging, generated assets, transfers and retention. Providers execute. Studio retains accounts/session/CSRF, per-user ownership, opaque mappings, history, request fences and browser delivery. MCP retains tools/annotations, signed-envelope verification and SDK content/errors. GPU Node Manager owns host lifecycle; Runtime owns inference/ExecuteFlow/compiled ExecutionPlan; Agent remains optional.

## Install and library contract

Python 3.11+ and Linux/POSIX local filesystem locking are required. The base package does not require MCP, Hub, Studio or an HTTP server. The optional HTTP adapter uses Starlette:

```sh
python -m pip install '.[http]'
```

```python
from flamoris_generation_controller.config import Settings
from flamoris_generation_controller.contracts import CallerContext
from flamoris_generation_controller.runtime import GenerationController

controller = GenerationController(Settings.from_env())
try:
    metadata = await controller.invoke("workflows.list", {}, context=CallerContext.internal())
finally:
    await controller.close()
```

Construct the runtime once per generation authority, never per caller/request. A lifetime ownership lock rejects a second runtime for the same output root before provider construction or journal recovery. It does not coordinate different storage roots/hosts or own the GPU. Library callers are trusted authority-process code; HTTP callers must authenticate.

## Internal HTTP API

The initial host is Generation MCP's existing HTTP listener; an extra daemon or port is unnecessary. Configure the private operator `FLAMORIS_CONTROLLER_TOKEN` with 32–512 printable ASCII credential characters. An unset token disables internal operations. Studio uses the same private value as `STUDIO_GENERATION_TOKEN` and sets `STUDIO_GENERATION_ENDPOINT` to the exact `/api/v1/generation` base. `STUDIO_GENERATION_NAMESPACE` must be empty. External Hub/MCP credentials and provenance signatures are separate.

POST `/api/v1/generation/{operation}` accepts a strict ordinary JSON argument object. Results are JSON objects, except `assets.get`, which returns bounded image bytes. No MCP envelope, SDK object, identity header or caller-provided provenance enters this contract. The configured service credential grants the trusted backend the bounded operation surface; Studio still enforces all user ownership. See [API contract](docs/API.md).

## Retained behavior and storage

The builtin Image recipes, Irodori Speech, SheetSage2 transcription and ComfyUI music retain schemas 1, 4, 6 and 15, respectively. The standalone schema-5 music provider has been retired. Saved IDs remain discoverable and archived media stays available through the existing asset tools. The separately requested [ComfyWorkFlow registration](docs/COMFY_REGISTRATION.md) adds immutable checkpoint txt2img/img2img profiles and managed reference-image generation using new schema 7. Retired schema 2/3, versioning/v3/qualification and Runtime delegation remain unavailable. The [production reference profiles](docs/REFERENCE_IMAGES.md) add IPAdapter appearance/style and prepared-map ControlNet conditioning with schema 8 and a matching Studio UI. Live provider acceptance is still pending.

Reservations are journaled before submission. Unknown acceptance or journal commit remains reserved across disconnect/restart and is never retried or released implicitly. Scoped cancellation, immutable input leases, output roles, archive retrieval, transfer and retention keep their existing protections. Retired active debt stays opaque and reserved. [Migration and rollback](docs/MIGRATION.md) describes unchanged storage and the new ownership lock.

For the retired standalone music provider, review [storage and reservation
handling](docs/STORAGE.md) before upgrading. Use [the ComfyUI music
configuration](docs/YUE2_NATIVE_MUSIC.md) for new compositions and renders.

The optional [resident Irodori HTTP transport](docs/IRODORI_HTTP.md) connects the existing Speech recipe to an already running API, with a distinct contract profile and bounded WAV results.

## Development and evidence

```sh
python -m pip install -e '.[dev,http]'
ruff check .
ruff format --check .
pytest
python -m build
```

Normal tests use fake providers, bounded media and isolated storage. They exercise original domain behavior, authentication/permissions/bounds, duplicate processes, shared admission and unknown/restart/no-replay. Generation MCP and Studio own their adapter/integration and account-isolation tests. Installed-wheel checks import core without MCP. These checks do not attest real GPU/model readiness or deploy anything.

- [Architecture](docs/ARCHITECTURE.md)
- [Implementation inventory and decisions](docs/IMPLEMENTATION.md)
- [API contract](docs/API.md)
- [Migration and rollback](docs/MIGRATION.md)
- [Contributor instructions](AGENTS.md)
- [AI progress](https://github.com/flamoris-jp/flamoris-ai/blob/main/PROGRESS.md)
- [Repository policy](https://github.com/flamoris-jp/flamoris-commons/blob/main/docs/repository-policy.md)

## 日本語

StudioとGeneration MCPが、同じControllerの生成処理・実行予約を使う実装です。Studioは認証付きHTTP APIへ直接接続し、MCPには外部向けの変換処理を残します。元の生成機能と保存形式は維持し、旧独自ComfyWorkFlow機能は復活させていません。実機への反映・既存実行の整理・provider受け入れは別の作業です。

## License and support

Code and documentation are [Apache-2.0](LICENSE) unless otherwise stated. Retained domain source originates from FLAMORIS Generation MCP. Models, datasets, media and provider/generated assets may have separate terms. FLAMORIS is provided as-is without guaranteed individual support.

## Updater packaging

See [repository-owned library distribution](docs/UPDATER.md). Generation MCP publishes the runnable image and installation catalog; Controller is not a second service.

Reference speech through the resident HTTP adapter: [contract and limits](docs/REFERENCE_SPEECH.md).
