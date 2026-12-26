"""One generation runtime and lifecycle shared by every trusted adapter."""

import asyncio
import inspect
import logging

import httpx
from flamoris_update_core.admission import guarded, register_boot

from . import __version__
from .authority import Authority
from .capabilities import Capability, CapabilityRegistry
from .comfyui import ComfyUIClient
from .config import Settings
from .contracts import (
    EXTERNAL_ONLY,
    INTERNAL_OPERATIONS,
    OPERATIONS,
    AssetContent,
    CallerContext,
    ControllerError,
)
from .input_uploads import InputUploads
from .inputs import ManagedInputs
from .jobs import JobStore
from .models import ModelCatalog
from .nano import NanoProvider
from .omni import OmniProvider
from .postprocess_comfy import CAPABILITY as POSTPROCESS_CAPABILITY
from .postprocess_comfy import enabled_templates
from .providers import ProviderRegistry
from .providers.comfyui import ComfyUIProvider
from .providers.irodori import IrodoriConfig, IrodoriProvider
from .providers.irodori_http import IrodoriHTTPProvider
from .providers.sheetsage2 import SheetSage2Config, SheetSage2Provider
from .providers.yue2_native import NativeMusicProvider
from .retention import RetentionStore
from .seedvc import REQUIRED_NODES, SEEDVC_CAPABILITY, SEEDVC_PROVIDER, SEEDVC_TEMPLATE
from .speech import (
    SPEECH_CAPABILITY,
    SPEECH_PROVIDER,
    SPEECH_REFERENCE_TEMPLATE,
    SPEECH_TEMPLATE,
)
from .studio_lora import Training
from .transcription import (
    TRANSCRIPTION_CAPABILITY,
    TRANSCRIPTION_PROVIDER,
    TRANSCRIPTION_TEMPLATE,
)
from .transfers import AssetTransfers
from .workflows import WorkflowStore
from .yue2_native import NODES as NATIVE_MUSIC_NODES
from .yue2_native import PROVIDER as NATIVE_MUSIC_PROVIDER
from .yue2_native import TEMPLATES as NATIVE_MUSIC_TEMPLATES
from .yue2_native import NativeMusicConfig


class GenerationController:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        settings = settings or Settings.from_env()
        self.owner = Authority(settings.output_dir)
        self._closed = False
        self._monitor = None
        self._stop_monitor = asyncio.Event()
        self._pending_invocations = 0
        self._idle = asyncio.Event()
        self._idle.set()
        self._close_task: asyncio.Task[None] | None = None
        try:
            catalog = ModelCatalog(settings)
            native_music_config = (
                NativeMusicConfig.read(settings.yue2_comfy_config)
                if settings.yue2_comfy_config is not None
                else None
            )
            if native_music_config is not None and not NATIVE_MUSIC_NODES <= set(
                settings.declared_comfy_nodes
            ):
                raise ValueError("Native Music requires explicit node approval")
            postprocess_templates = enabled_templates(settings)
            seedvc_enabled = bool(
                settings.seedvc_comfy_manifest
                and REQUIRED_NODES <= set(settings.declared_comfy_nodes)
            )
            gemini_configured = bool(settings.nano_key_file or settings.nano_api_key)
            nano_enabled = gemini_configured and settings.nano_monthly_calls != 0
            omni_enabled = gemini_configured and settings.omni_monthly_calls != 0
            workflows = WorkflowStore(
                catalog,
                settings.workflow_dir,
                speech_enabled=settings.irodori_config is not None
                or settings.irodori_url is not None,
                speech_http=settings.irodori_url is not None,
                native_music_config=native_music_config,
                transcription_enabled=settings.sheetsage2_config is not None,
                postprocess_templates=postprocess_templates,
                nano_enabled=nano_enabled,
                omni_enabled=omni_enabled,
                seedvc_enabled=seedvc_enabled,
                declared_comfy_nodes=settings.declared_comfy_nodes,
            )
            client = ComfyUIClient(settings, transport)
            comfyui = ComfyUIProvider(client, catalog, workflows)
            retained_copy_store_available = (
                comfyui.input_copies is not None and comfyui.input_copies.available()
            )
            providers = ProviderRegistry((comfyui,))
            routes = {"image.generate": "comfyui"} if nano_enabled else {}
            initial = [
                Capability(
                    capability_id="image.generate",
                    provider_id="comfyui",
                    runtime_id="janku",
                    workflow_templates=(
                        "text-to-image",
                        "text-to-image-lora",
                        "registered-comfy",
                    ),
                )
            ]
            if {"LoadImage", "CreateVideo", "SaveVideo"} <= set(settings.declared_comfy_nodes) and (
                {
                    "WanImageToVideo",
                    "WanFirstLastFrameToVideo",
                    "MiniMaxH3ImageToVideo",
                    "LTXVImgToVideo",
                }
                & set(settings.declared_comfy_nodes)
            ):
                if omni_enabled:
                    routes["video.generate"] = "comfyui"
                initial.append(
                    Capability(
                        capability_id="video.generate",
                        provider_id="comfyui",
                        runtime_id="comfyui",
                        workflow_templates=("registered-video",),
                    )
                )
            capabilities = CapabilityRegistry(tuple(initial), legacy_routes=routes)
            if omni_enabled:
                omni = OmniProvider(settings, transport)
                providers.register(omni)
                capabilities.register(
                    Capability("video.generate", "gemini-omni", "gemini", (omni.model,))
                )
            if nano_enabled:
                nano = NanoProvider(settings, transport)
                providers.register(nano)
                capabilities.register(
                    Capability("image.generate", "gemini", "gemini", ("nano-banana-3",))
                )
            if settings.irodori_config is not None or settings.irodori_url is not None:
                providers.register(
                    IrodoriHTTPProvider(
                        settings,
                        settings.output_dir / "irodori-http-staging",
                        transport=transport,
                    )
                    if settings.irodori_url is not None
                    else IrodoriProvider(
                        IrodoriConfig.read(settings.irodori_config),
                        settings.output_dir / "irodori-staging",
                    )
                )
                capabilities.register(
                    Capability(
                        capability_id=SPEECH_CAPABILITY,
                        provider_id=SPEECH_PROVIDER,
                        runtime_id="irodori-server-no-reference-v1"
                        if settings.irodori_url is not None
                        else "irodori-no-reference-v1",
                        workflow_templates=(SPEECH_REFERENCE_TEMPLATE, SPEECH_TEMPLATE)
                        if settings.irodori_url is not None
                        else (SPEECH_TEMPLATE,),
                    )
                )
            if native_music_config is not None:
                providers.register(NativeMusicProvider(client, catalog, native_music_config))
                for template, operation in zip(
                    NATIVE_MUSIC_TEMPLATES,
                    ("music.compose", "music.native.generate"),
                    strict=True,
                ):
                    capabilities.register(
                        Capability(
                            capability_id=operation,
                            provider_id=NATIVE_MUSIC_PROVIDER,
                            runtime_id="comfyui",
                            workflow_templates=(template,),
                        )
                    )
            sheetsage2 = None
            if settings.sheetsage2_config is not None:
                sheetsage2 = SheetSage2Provider(
                    SheetSage2Config.read(settings.sheetsage2_config),
                    settings.output_dir / "sheetsage2-staging",
                )
                providers.register(sheetsage2)
                capabilities.register(
                    Capability(
                        capability_id=TRANSCRIPTION_CAPABILITY,
                        provider_id=TRANSCRIPTION_PROVIDER,
                        runtime_id="sheetsage2-cpu-v1",
                        workflow_templates=(TRANSCRIPTION_TEMPLATE,),
                    )
                )
            if postprocess_templates:
                capabilities.register(
                    Capability(
                        capability_id=POSTPROCESS_CAPABILITY,
                        provider_id="comfyui",
                        runtime_id="comfyui",
                        workflow_templates=postprocess_templates,
                    )
                )
            if seedvc_enabled:
                capabilities.register(
                    Capability(
                        capability_id=SEEDVC_CAPABILITY,
                        provider_id=SEEDVC_PROVIDER,
                        runtime_id="comfyui",
                        workflow_templates=(SEEDVC_TEMPLATE,),
                    )
                )
            retention = None
            maintenance = comfyui.retention()
            if maintenance is not None:
                retention = RetentionStore(
                    settings.output_dir,
                    {
                        "comfyui": maintenance,
                    },
                )
            jobs = JobStore(workflows, providers, capabilities, settings.output_dir, retention)

            transfers = AssetTransfers(
                jobs,
                max_bytes=settings.transfer_max_bytes,
                disk_bytes=settings.transfer_disk_bytes,
            )

            inputs = ManagedInputs(transfers, settings.output_dir / "managed-inputs")
            uploads = InputUploads(inputs)
            # Provider construction precedes JobStore/ManagedInputs because the input lease
            # validates the shared Hub reservation. Wire the adapter only after both exist.
            comfyui.managed_inputs = inputs
            if omni_enabled:
                omni.managed_inputs = inputs
            if nano_enabled:
                nano.managed_inputs = inputs
            if settings.irodori_url is not None:
                providers.get("irodori").managed_inputs = inputs
            if sheetsage2 is not None:
                sheetsage2.managed_inputs = inputs

            self.settings = settings
            self.catalog = catalog
            self._lora_lock = asyncio.Lock()
            self.workflows = workflows
            self.client = client
            self.comfyui = comfyui
            self.retained_copy_store_available = retained_copy_store_available
            self.providers = providers
            self.capabilities = capabilities
            self.retention = retention
            self.jobs = jobs
            self.training = Training(self)
            self.transfers = transfers
            self.inputs = inputs
            self.uploads = uploads
            register_boot("flamoris-generation-controller")
        except BaseException:
            self.owner.close()
            raise

    async def close(self):
        if self._close_task is None:
            # Reject new work immediately; every closer joins the same cleanup.
            self._closed = True
            self._close_task = asyncio.create_task(self._shutdown())
        # Cancellation of a host/request waiter cannot release ownership early.
        await asyncio.shield(self._close_task)

    async def _monitor_google(self):
        while not self._closed:
            try:
                await asyncio.wait_for(self._stop_monitor.wait(), timeout=5)
                return
            except TimeoutError:
                pass
            if self._closed:
                return
            self.owner.check()
            try:
                await self.jobs.refresh_google()
                await self.training.refresh()
            except (ValueError, OSError, RuntimeError):
                logging.getLogger(__name__).warning("Background job refresh deferred")

    async def _shutdown(self):
        self._stop_monitor.set()
        await self._idle.wait()
        try:
            if self._monitor:
                await asyncio.gather(self._monitor, return_exceptions=True)
            await self.providers.close()
        finally:
            self.owner.close()

    async def _provider_availability(self):
        health = await self.providers.health()
        return health, {item["id"]: item.get("available") is True for item in health}

    async def health(self):
        provider_health, _ = await self._provider_availability()
        return {
            "healthy": True,
            "version": __version__,
            "deployment": {
                "reservation_scope": "process",
                "single_instance_required": True,
            },
            "controller": {"api_version": 1, "authority_lock": "output-root"},
            **self.jobs.activity(),
            "providers": provider_health,
            "managed_input_support": {
                "ready": self.retained_copy_store_available
                and self.comfyui.input_copies.available(),
                "reference_execution": "checkpoint-comfy-v1",
                "retained_copy_store_available": self.retained_copy_store_available
                and self.comfyui.input_copies.available(),
            },
            "provider": "comfyui",
            "provider_health": {
                key: value for key, value in provider_health[0].items() if key != "id"
            },
        }

    @guarded(ControllerError)
    async def invoke(self, operation: str, arguments: dict, *, context: CallerContext):
        if not isinstance(context, CallerContext) or operation not in context.permissions:
            raise ControllerError("forbidden")
        if operation in EXTERNAL_ONLY:
            if context.source != "external-mcp":
                raise ControllerError("forbidden")
        elif operation not in OPERATIONS and context.source != "internal-service":
            raise ControllerError("forbidden")
        if self._closed:
            raise ControllerError("authority_unavailable")
        self.owner.check()
        request_type = EXTERNAL_ONLY.get(operation) or INTERNAL_OPERATIONS.get(operation)
        if request_type is None:
            raise ControllerError("unknown_operation")
        args = request_type.model_validate(arguments).model_dump()
        if self._monitor is None or self._monitor.done():
            self._monitor = asyncio.create_task(self._monitor_google())
        self._pending_invocations += 1
        self._idle.clear()
        try:
            return await self._invoke(operation, args, context)
        finally:
            self._pending_invocations -= 1
            if not self._pending_invocations:
                self._idle.set()

    async def _invoke(self, operation: str, args: dict, context: CallerContext):
        if operation == "training.audio":
            result = await self.training.audio(**args)
        elif operation == "training.score":
            result = self.training.score(**args)
        elif operation in {"training.start", "training.status"}:
            result = await self.training.invoke(**args)
        elif operation == "system.health":
            result = await self.health()
        elif operation in {"capabilities.list", "capabilities.get"}:
            _, availability = await self._provider_availability()
            result = (
                {"capabilities": self.capabilities.list(availability)}
                if operation == "capabilities.list"
                else self.capabilities.get(args["capability_id"], availability)
            )
        elif operation in EXTERNAL_ONLY:
            from .lora_registry import Registry

            registry = Registry(self.workflows, context.provenance, operation)
            async with self._lora_lock:
                result = await registry.run(self.client, **args)
        elif operation == "models.list":
            result = {"models": self.catalog.list(args["kind"])}
        elif operation == "comfy.register" and args["declaration"] is not None:
            from .lora_registry import check_parent
            from .lora_training import PROFILE, compile_sheet

            if args["declaration"] == PROFILE:
                graph, declaration = compile_sheet(args["graph"])
                args = {**args, "graph": graph, "declaration": declaration}
            await check_parent(self.workflows, context.provenance, args["graph"])
            specs = await self.client.object_info(args["graph"])
            result = self.workflows.definitions.register(**args, node_specs=specs)
        elif (
            operation == "jobs.status"
            and context.source == "external-mcp"
            and args["job_id"].startswith("recent")
        ):
            result = await self.jobs.recent(args["job_id"], context.provenance)
        elif (
            operation == "jobs.cancel"
            and context.source == "external-mcp"
            and args["job_id"].startswith("confirmed-")
        ):
            result = await self.jobs.reconcile_omni(args["job_id"], context.provenance)
        elif operation == "jobs.submit":
            if context.source != "external-mcp":
                from .lora_training import is_training
                from .workflows import DeclaredRecipe

                recipe = self.workflows.get(args["workflow_id"])
                if isinstance(recipe, DeclaredRecipe):
                    graph = self.workflows.definitions.get(recipe.definition_id)[1]
                    if is_training(graph):
                        raise ControllerError("forbidden")
            result = await self.jobs.submit(args["workflow_id"], provenance=context.provenance)
        elif operation == "assets.get":
            asset, data, media_format = await self.jobs.get_asset(args["asset_id"])
            result = AssetContent(data, asset["mime_type"], media_format)
        else:
            handlers = {
                "models.get": self.catalog.get,
                "workflows.list": self.workflows.list,
                "workflows.build": self.workflows.build,
                "workflows.save": self.workflows.save,
                "comfy.register": self.workflows.definitions.register,
                "comfy.get": self.workflows.definitions.inspect,
                "jobs.status": self.jobs.status,
                "jobs.external.list": self.jobs.list_external,
                "jobs.external.wait": self.jobs.external_wait,
                "jobs.external.detach": self.jobs.external_wait,
                "jobs.result": self.jobs.result,
                "jobs.cancel": self.jobs.cancel,
                "assets.list": self.jobs.list_assets,
                "assets.delete": self.jobs.delete_asset,
                "assets.prepare": self.transfers.prepare,
                "assets.read": self.transfers.read,
                "inputs.create": self.inputs.create,
                "inputs.get": self.inputs.get,
                "inputs.delete": self.inputs.delete,
                "inputs.upload.begin": self.uploads.begin,
                "inputs.upload.write": self.uploads.write,
                "inputs.upload.finish": self.uploads.finish,
            }
            result = handlers[operation](**args)
            if inspect.isawaitable(result):
                result = await result
        self.owner.check()
        return result
