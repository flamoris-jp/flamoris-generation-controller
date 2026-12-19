"""ComfyUI implementation of the provider-neutral generation contract."""

import asyncio
import hashlib
import logging
import os
from pathlib import Path

from .. import postprocess_comfy as post
from ..asset_files import AssetFiles
from ..comfyui import ComfyUIClient
from ..durable import Records
from ..image_decode import decode_image
from ..image_upscale import contract, input_dimensions, output_item, verified_image
from ..lora_training import TrainingInputError, check_dimensions, is_training
from ..models import ModelCatalog
from ..reference_comfy import IMAGE_NODES, ReferenceRecipe
from ..seedvc import MAX_OUTPUT_BYTES, SEEDVC_CAPABILITY, SeedVCRecipe
from ..seedvc_comfy import (
    build_seedvc_prompt,
    decode_seedvc_flac,
    seedvc_output_item,
    validate_seedvc_nodes,
)
from ..video import VIDEO_BYTES, owned_video_output, verify_mp4, video_parameters
from ..workflows import (
    DeclaredRecipe,
    Recipe,
    RegisteredRecipe,
    VideoRecipe,
    WorkflowStore,
    build_prompt,
)
from .base import (
    GenerationRequest,
    JobSnapshot,
    OutputPayloadInvalid,
    OutputRole,
    ProviderError,
    ProviderHealth,
    ProviderJob,
    ProviderOutput,
    SubmissionRejected,
)
from .comfyui_inputs import ComfyUIInputs
from .comfyui_retention import ComfyUIRetention

logger = logging.getLogger(__name__)

MEDIA_TYPES = {
    ".mp4": ("video", "video/mp4"),
    ".png": ("image", "image/png"),
    ".jpg": ("image", "image/jpeg"),
    ".jpeg": ("image", "image/jpeg"),
    ".webp": ("image", "image/webp"),
}
STATUSES = {
    "queued",
    "running",
    "completed",
    "failed",
    "cancel_requested",
    "cancelled",
    "unknown",
}


class ComfyUIProvider:
    provider_id = "comfyui"

    def __init__(
        self,
        client: ComfyUIClient,
        catalog: ModelCatalog,
        workflows: WorkflowStore | None = None,
        managed_inputs=None,
    ):
        self.client = client
        self.catalog = catalog
        self.workflows = workflows
        self.managed_inputs = managed_inputs
        settings = client.settings
        self.input_copies = (
            ComfyUIInputs(
                settings.comfyui_input_root,
                state_root=settings.output_dir,
                max_files=settings.provider_input_max_files,
                max_bytes=settings.provider_input_max_bytes,
            )
            if settings.comfyui_input_root is not None
            else None
        )
        self._outputs: dict[tuple[str, str], dict] = {}
        self._output_nodes: dict[str, str] = {}
        self._videos: dict[str, tuple[str, dict]] = {}
        self._upscales: dict[str, tuple[str, dict | None]] = {}
        self._upscale_receipts = Records(settings.output_dir, "image-upscale-receipts-v1", 16384)
        self._post_runs = {}
        self._post_root = settings.output_dir / "video-postprocess-sources-v1"
        self._seedvc_receipts = Records(settings.output_dir, "seedvc-comfy-receipts-v1", 16384)
        self._seedvc_runs = {}

    def restore_image_upscale(self, recipe, job_id, execution_id):
        if not isinstance(recipe, DeclaredRecipe):
            return
        from ..declared_comfy import render

        _name, graph, decl, _reference = self.workflows.definitions.get(recipe.definition_id)
        expected = contract(render(graph, decl, recipe.parameters), decl)
        if expected is None:
            return
        try:
            receipt = self._upscale_receipts.read(job_id + ".json")
            if (
                not receipt
                or receipt.get("version") != 1
                or receipt.get("job_id") != job_id
                or receipt.get("definition_id") != recipe.definition_id
                or receipt.get("expected") != expected
                or receipt.get("input", {}).get("input_id")
                != recipe.images[expected["source_role"]]
            ):
                raise ValueError("Invalid upscale receipt")
        except (ValueError, OSError, KeyError, TypeError):
            self._upscales[execution_id] = (job_id, None)
            return
        self._upscales[execution_id] = (job_id, expected)

    def restore_video(self, recipe, job_id, execution_id):
        """Restore output expectations for acknowledged work, without posting again."""
        if isinstance(recipe, VideoRecipe):
            from ..declared_comfy import render, validate

            _name, graph, decl, _reference = self.workflows.definitions.get(recipe.definition_id)
            prompt = render(graph, decl, {**recipe.parameters, **recipe.images})
            declaration = decl.model_dump()
            for spec in declaration["parameters"].values():
                if spec["role"] != "managed_input":
                    spec.update(default=None, required=True)
            validate(
                prompt,
                declaration,
                self.workflows.definitions.declared_specs(recipe.definition_id),
                {node["class_type"] for node in graph.values()},
            )
            self._videos[execution_id] = (job_id, video_parameters(prompt, decl))

    def retention(self) -> ComfyUIRetention | None:
        root = self.client.settings.comfyui_output_root
        return ComfyUIRetention(root, self._outputs) if root is not None else None

    async def health(self) -> ProviderHealth:
        raw = await self.client.health()
        available = raw.get("available") is True
        return ProviderHealth(
            available=available,
            details={key: value for key, value in raw.items() if key != "available"},
        )

    async def submit(self, request: GenerationRequest, job_id: str) -> ProviderJob:
        if isinstance(request.payload, post.POST_RECIPES):
            return await self._submit_postprocess(request, job_id)
        if isinstance(request.payload, SeedVCRecipe):
            return await self._submit_seedvc(request, job_id)
        operation = (
            "video.generate" if isinstance(request.payload, VideoRecipe) else "image.generate"
        )
        if request.operation != operation or not isinstance(
            request.payload, (Recipe, RegisteredRecipe, ReferenceRecipe, DeclaredRecipe)
        ):
            raise SubmissionRejected("ComfyUI recipe/capability mismatch")
        try:
            if self.workflows is not None:
                prompt = self.workflows.prompt(request.payload, job_id)
            else:
                prompt = build_prompt(request.payload, self.catalog)
                prompt["7"]["inputs"]["filename_prefix"] = f"flamoris/{job_id}"
        except ValueError as exc:
            raise SubmissionRejected(str(exc)[:300]) from exc
        output_node = (
            self.workflows.definitions.output_node(request.payload) if self.workflows else "7"
        )
        if isinstance(request.payload, DeclaredRecipe):
            try:
                specs = await self.client.object_info(prompt)
                # Validate before staging/POST; output prefixes are assigned afterwards.
                checked = self.workflows.definitions.prompt(request.payload)
                self.workflows.definitions.validate_declared_prompt(
                    request.payload.definition_id, checked, specs
                )
            except (ValueError, TimeoutError) as exc:
                raise SubmissionRejected(
                    str(exc)[:300] or "Node specification check timed out"
                ) from exc
        if (
            isinstance(request.payload, (ReferenceRecipe, DeclaredRecipe))
            and request.payload.images
            or (isinstance(request.payload, RegisteredRecipe) and request.payload.reference_image)
        ):
            return await self._submit_reference(request.payload, prompt, job_id)
        execution_id = await self.client.submit(prompt, job_id)
        self._output_nodes[execution_id] = output_node
        return ProviderJob(execution_id=execution_id)

    def restore_postprocess(self, recipe, job_id, execution_id):
        if isinstance(recipe, post.POST_RECIPES):
            self._output_nodes[execution_id] = "9"
            self._post_runs[execution_id] = (job_id, recipe)

    def _post_records(self, job_id):
        return Records(self._post_root, job_id, 16384)

    def _post_source_budget(self):
        # Private source snapshots are retained; no automatic deletion of media.
        if self._post_root.exists():
            if self._post_root.is_symlink():
                raise ValueError("Invalid postprocess source root")
            count = total = 0
            with os.scandir(self._post_root) as entries:
                for entry in entries:
                    count += 1
                    if count >= 128 or not entry.is_dir(follow_symlinks=False):
                        raise ValueError("Postprocess source snapshot count exceeded")
                    with AssetFiles(self._post_root, entry.name, create=False) as files:
                        total += files.size("source.mp4") or 0
            return 512 * 1024**2 - total
        return 512 * 1024**2

    async def _submit_postprocess(self, request, job_id):
        recipe = request.payload
        settings = self.client.settings
        if (
            request.operation != post.CAPABILITY
            or recipe.template not in post.enabled_templates(settings)
            or self.managed_inputs is None
            or self.input_copies is None
            or not self.input_copies.available()
        ):
            raise SubmissionRejected("Postprocess policy or managed video storage unavailable")
        posted = False
        try:
            if self._post_records(job_id).read("request.json") is not None:
                raise ValueError("Postprocess request already recorded")
            async with self.managed_inputs.stage(
                job_id,
                {"source_video": recipe.parameters.source_video},
                {"source_video": {"video/mp4"}},
            ) as readers:
                reader = readers["source_video"]
                data = bytearray()
                async for chunk in reader.chunks():
                    if len(data) + len(chunk) > post.MAX_VIDEO_INPUT_BYTES:
                        raise ValueError("Postprocess source exceeds byte limit")
                    data.extend(chunk)
                payload = bytes(data)
                source = post.clip_from(payload)
                output = post.target_clip(recipe, source)
                graph = post.build_prompt(recipe, job_id, source, output)
                post.validate_installed(graph, await self.client.object_info(graph))
                if len(payload) > self._post_source_budget():
                    raise ValueError("Postprocess private source quota exceeded")
                prepared = post.prepare_provider_input(recipe, payload, source)
                with AssetFiles(self._post_root, job_id) as files:
                    files.write("source.mp4", payload, replace=False)
                    fd = os.open("source.mp4", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=files.fd)
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                self._post_records(job_id).write(
                    "request.json",
                    {
                        "version": 1,
                        "job_id": job_id,
                        "recipe": recipe.model_dump(mode="json"),
                        "manifest": post.manifest(settings, recipe),
                        "source_sha256": hashlib.sha256(payload).hexdigest(),
                    },
                )
                graph["1"]["inputs"]["file"] = self.input_copies.stage(
                    job_id, prepared, "video/mp4"
                )
                self.input_copies.before_post(job_id)
                posted = True
                execution_id = await self.client.submit(graph, job_id)
                self.restore_postprocess(recipe, job_id, execution_id)
                self.input_copies.bind(job_id, execution_id)
                return ProviderJob(execution_id, {"source_video": dict(reader.metadata)})
        except BaseException as exc:
            if not posted or isinstance(exc, SubmissionRejected):
                try:
                    self.input_copies.rejected(job_id)
                except (OSError, ValueError):
                    logger.warning("Rejected postprocess copy requires reconciliation")
                if isinstance(exc, Exception):
                    raise SubmissionRejected(
                        "Postprocess input or node validation rejected"
                    ) from None
            raise

    def _post_receipt(self, execution_id):
        job_id, recipe = self._post_runs[execution_id]
        receipt = self._post_records(job_id).read("request.json")
        if (
            not receipt
            or receipt.get("version") != 1
            or receipt.get("job_id") != job_id
            or receipt.get("recipe") != recipe.model_dump(mode="json")
            or receipt.get("manifest") != post.manifest(self.client.settings, recipe)
        ):
            raise ProviderError("Postprocess receipt unavailable; reconcile without replay")
        return job_id, recipe, receipt

    async def _checked_postprocess(self, execution_id, raw):
        if raw.get("status") != "completed":
            return self._owned_observation(raw)
        job_id, recipe, receipt = self._post_receipt(execution_id)
        try:
            item = post.output_item(raw, job_id)
            with AssetFiles(self._post_root, job_id, create=False) as files:
                source_data = files.read("source.mp4", post.MAX_VIDEO_INPUT_BYTES)
            if (
                source_data is None
                or hashlib.sha256(source_data).hexdigest() != receipt["source_sha256"]
            ):
                raise ProviderError("Postprocess source identity unavailable")
            source = post.clip_from(source_data)
            output = post.target_clip(recipe, source)
            with AssetFiles(self.client.settings.output_dir, job_id) as files:
                data = files.read("000.mp4", post.MAX_VIDEO_INPUT_BYTES)
            if data is None:
                candidate = await self.client.download(item)
                data = post.finalize(source_data, candidate, source, output)
            post.verify_final(source_data, data, output)
            verified = {
                "sha256": hashlib.sha256(data).hexdigest(),
                "width": output.width,
                "height": output.height,
                "fps": output.fps,
                "frames": output.frames,
            }
            if receipt.get("output") is not None and receipt["output"] != verified:
                raise ValueError("Postprocess output identity changed")
        except (ValueError, KeyError, TypeError, OutputPayloadInvalid):
            return JobSnapshot(status="failed", error={"code": "postprocess_output_invalid"})
        with AssetFiles(self.client.settings.output_dir, job_id) as files:
            if files.size("000.mp4") is None:
                files.write("000.mp4", data, replace=False)
            fd = os.open("000.mp4", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=files.fd)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        self._post_records(job_id).write("request.json", {**receipt, "output": verified})
        return JobSnapshot(
            status="completed",
            outputs=(
                ProviderOutput(
                    "000", "clip.mp4", "video", "video/mp4", OutputRole("video", "video_clip")
                ),
            ),
            metadata={"video_postprocess": verified, "result_validation": "passed"},
        )

    def restore_seedvc(self, recipe, job_id, execution_id):
        if isinstance(recipe, SeedVCRecipe):
            self._output_nodes[execution_id] = "4"
            self._seedvc_runs[execution_id] = (job_id, recipe)

    async def _submit_seedvc(self, request, job_id):
        from ..seedvc import REQUIRED_NODES, validate_seedvc_inputs

        settings = self.client.settings
        if (
            request.operation != SEEDVC_CAPABILITY
            or not settings.seedvc_comfy_manifest
            or not REQUIRED_NODES <= set(settings.declared_comfy_nodes)
            or self.managed_inputs is None
            or self.input_copies is None
            or not self.input_copies.available()
        ):
            raise SubmissionRejected("SeedVC ComfyUI policy or managed audio storage unavailable")
        recipe = request.payload
        p = recipe.parameters
        prompt = build_seedvc_prompt(p, job_id)
        posted = False
        try:
            validate_seedvc_nodes(await self.client.object_info(prompt), prompt)
            roles = {"source_audio": p.source_audio, "reference_audio": p.reference_audio}
            async with self.managed_inputs.stage(
                job_id, roles, {key: {"audio/wav"} for key in roles}
            ) as readers:
                payloads, metadata = {}, {}
                for role, reader in readers.items():
                    data = bytearray()
                    async for chunk in reader.chunks():
                        if len(data) + len(chunk) > 8 * 1024**2:
                            raise ValueError("SeedVC input exceeds byte limit")
                        data.extend(chunk)
                    payloads[role] = bytes(data)
                    metadata[role] = dict(reader.metadata)
                source, _ = validate_seedvc_inputs(
                    payloads["source_audio"], payloads["reference_audio"]
                )
                for node, role in (("1", "source_audio"), ("2", "reference_audio")):
                    prompt[node]["inputs"]["audio"] = self.input_copies.stage(
                        job_id, payloads[role], "audio/wav"
                    )
                self._seedvc_receipts.write(
                    job_id + ".json",
                    {
                        "version": 1,
                        "job_id": job_id,
                        "recipe": recipe.model_dump(mode="json"),
                        "source_seconds": source["duration_seconds"],
                        "manifest": settings.seedvc_comfy_manifest,
                    },
                )
                self.input_copies.before_post(job_id)
                posted = True
                execution_id = await self.client.submit(prompt, job_id)
                self.restore_seedvc(recipe, job_id, execution_id)
                self.input_copies.bind(job_id, execution_id)
                return ProviderJob(execution_id, metadata)
        except BaseException as exc:
            if not posted or isinstance(exc, SubmissionRejected):
                try:
                    self.input_copies.rejected(job_id)
                except (OSError, ValueError):
                    logger.warning("Rejected SeedVC copy requires reconciliation")
                if isinstance(exc, Exception):
                    raise SubmissionRejected("SeedVC input or node validation rejected") from None
            raise

    def _seedvc_receipt(self, execution_id):
        job_id, recipe = self._seedvc_runs[execution_id]
        receipt = self._seedvc_receipts.read(job_id + ".json")
        if (
            not receipt
            or receipt.get("version") != 1
            or receipt.get("job_id") != job_id
            or receipt.get("recipe") != recipe.model_dump(mode="json")
            or receipt.get("manifest") != self.client.settings.seedvc_comfy_manifest
        ):
            raise ProviderError("SeedVC receipt unavailable; reconcile without replay")
        return job_id, recipe, receipt

    async def _checked_seedvc(self, execution_id, raw):
        from ..seedvc import validate_seedvc_output

        if raw.get("status") != "completed":
            return self._owned_observation(raw)
        job_id, recipe, receipt = self._seedvc_receipt(execution_id)
        try:
            item = seedvc_output_item(raw, job_id)
            with AssetFiles(self.client.settings.output_dir, job_id) as files:
                wav = files.read("000.wav", MAX_OUTPUT_BYTES)
            if wav is None:
                flac = await self.client.download(item)
                wav = decode_seedvc_flac(flac, recipe.parameters, receipt["source_seconds"])
            meta = validate_seedvc_output(wav, recipe.parameters, receipt["source_seconds"])
            verified = {**meta, "sha256": hashlib.sha256(wav).hexdigest()}
            if receipt.get("output") is not None and receipt["output"] != verified:
                raise ValueError("SeedVC output identity changed")
        except (ValueError, KeyError, TypeError, OutputPayloadInvalid):
            return JobSnapshot(status="failed", error={"code": "seedvc_output_invalid"})
        with AssetFiles(self.client.settings.output_dir, job_id) as files:
            if files.size("000.wav") is None:
                files.write("000.wav", wav, replace=False)
            fd = os.open("000.wav", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=files.fd)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        self._seedvc_receipts.write(job_id + ".json", {**receipt, "output": verified})
        return JobSnapshot(
            status="completed",
            outputs=(
                ProviderOutput(
                    "000", "voice.wav", "audio", "audio/wav", OutputRole("audio", "audio")
                ),
            ),
            metadata={"audio": meta, "result_validation": "passed"},
        )

    async def _submit_reference(self, recipe, prompt, job_id):
        if (
            self.managed_inputs is None
            or self.input_copies is None
            or not self.input_copies.available()
        ):
            raise SubmissionRejected("Managed reference image storage is not available")
        output_node = self.workflows.definitions.output_node(recipe) if self.workflows else "7"
        posted = False
        upscale_receipt = None
        declared = isinstance(recipe, DeclaredRecipe)
        training = declared and is_training(prompt)
        try:
            decl = self.workflows.definitions.get(recipe.definition_id)[2] if declared else None
            images = (
                recipe.images
                if isinstance(recipe, (ReferenceRecipe, DeclaredRecipe))
                else {"reference_image": recipe.reference_image}
            )
            async with self.managed_inputs.stage(
                job_id,
                images,
                {key: {"image/png", "image/jpeg", "image/webp"} for key in images},
                training=training,
            ) as readers:
                metadata = {}
                for role, reader in readers.items():
                    data = bytearray()
                    async for part in reader.chunks():
                        data.extend(part)
                        if len(data) > 8 * 1024**2:
                            raise ValueError("Reference image exceeds byte limit")
                    payload = bytes(data)
                    dimensions = decode_image(payload, reader.metadata["mime_type"])
                    if declared:
                        if training:
                            source = decl.parameters[role].targets[0].node
                            check_dimensions(prompt, dimensions, source, role)
                        expected = contract(prompt, decl)
                        if expected is not None:
                            dimensions = input_dimensions(
                                payload, reader.metadata["mime_type"], expected
                            )
                            approved = self.catalog.approve_upscale(expected["model_name"])
                            upscale_receipt = {
                                "version": 1,
                                "job_id": job_id,
                                "definition_id": recipe.definition_id,
                                "expected": expected,
                                "input": dict(reader.metadata),
                                "input_dimensions": dimensions,
                                "model": {k: approved[k] for k in ("id", "sha256", "native_scale")},
                            }
                    name = self.input_copies.stage(job_id, payload, reader.metadata["mime_type"])
                    if isinstance(recipe, DeclaredRecipe):
                        for target in decl.parameters[role].targets:
                            prompt[target.node]["inputs"][target.input] = name
                    else:
                        node = IMAGE_NODES[role] if isinstance(recipe, ReferenceRecipe) else "8"
                        prompt[node]["inputs"]["image"] = name
                    metadata[role] = dict(reader.metadata)
                if upscale_receipt is not None:
                    self._upscale_receipts.write(job_id + ".json", upscale_receipt)
                self.input_copies.before_post(job_id)
                posted = True
                execution_id = await self.client.submit(prompt, job_id)
                self._output_nodes[execution_id] = output_node
                if upscale_receipt is not None:
                    self._upscales[execution_id] = (job_id, upscale_receipt["expected"])
                if isinstance(recipe, VideoRecipe):
                    declaration = self.workflows.definitions.get(recipe.definition_id)[2]
                    self._videos[execution_id] = (job_id, video_parameters(prompt, declaration))
                self.input_copies.bind(job_id, execution_id)
                return ProviderJob(execution_id, metadata)

        except BaseException as exc:
            if not posted or isinstance(exc, SubmissionRejected):
                try:
                    self.input_copies.rejected(job_id)
                except (OSError, ValueError):
                    logger.warning("Rejected reference copy requires reconciliation")
                if isinstance(exc, Exception):
                    if isinstance(exc, TrainingInputError):
                        raise SubmissionRejected(str(exc)) from None
                    if training:
                        raise SubmissionRejected(
                            "Training input unavailable, invalid or over staging capacity"
                        ) from None
                    raise SubmissionRejected(
                        "Reference image staging or validation rejected"
                    ) from None
            raise

    def _normalize(self, execution_id: str, raw: dict) -> JobSnapshot:
        status = raw.get("status")
        if status not in STATUSES:
            raise ProviderError("ComfyUI returned an invalid normalized execution state")

        outputs = []
        declared_node = self._output_nodes.get(execution_id)
        if declared_node is None:
            raise ProviderError("Unknown ComfyUI execution; inspect only submitted jobs")
        selected = [item for item in raw.get("outputs", []) if item.get("node_id") == declared_node]
        if status == "completed" and not selected:
            raise ProviderError("ComfyUI returned no declared recipe output")
        video = self._videos.get(execution_id)
        if video and status == "completed" and len(selected) != 1:
            raise ProviderError("Video returned an unexpected output count")
        for index, item in enumerate(selected):
            try:
                filename = item["filename"]
                suffix = Path(filename).suffix.lower()
                media_kind, mime_type = MEDIA_TYPES[suffix]
                if video:
                    owned_video_output(item, video[0])
                    if suffix != ".mp4":
                        raise ValueError("Expected MP4")
                elif media_kind != "image":
                    raise ValueError("Expected an image output")
            except (KeyError, TypeError, ValueError):
                raise ProviderError("ComfyUI returned an unsupported output") from None
            output_id = f"{index:03d}"
            outputs.append(
                ProviderOutput(
                    output_id=output_id,
                    filename=filename,
                    media_kind=media_kind,
                    mime_type=mime_type,
                    role=OutputRole("video", "video_clip") if video else None,
                )
            )
            self._outputs[(execution_id, output_id)] = dict(item)

        error = raw.get("error")
        if error is not None and not isinstance(error, dict):
            raise ProviderError("ComfyUI returned an invalid normalized error")
        metadata = {key: raw[key] for key in ("cancel_supported", "reason") if key in raw}
        return JobSnapshot(
            status=status,
            error=error,
            outputs=tuple(outputs),
            metadata=metadata,
        )

    async def inspect(self, execution_id: str) -> JobSnapshot:
        if execution_id in self._post_runs:
            raw = await self.client.inspect(
                execution_id, input_preview_job=self._post_runs[execution_id][0]
            )
        else:
            raw = await self.client.inspect(execution_id)
        self._release_inputs(execution_id, raw)
        return await self._checked_snapshot(execution_id, raw)

    async def cancel(self, execution_id: str) -> JobSnapshot:
        if execution_id in self._post_runs:
            raw = await self.client.cancel(
                execution_id, input_preview_job=self._post_runs[execution_id][0]
            )
        else:
            raw = await self.client.cancel(execution_id)
        self._release_inputs(execution_id, raw)
        return await self._checked_snapshot(execution_id, raw)

    async def _checked_snapshot(self, execution_id, raw):
        if execution_id in self._post_runs:
            return await self._checked_postprocess(execution_id, raw)
        if execution_id in self._seedvc_runs:
            return await self._checked_seedvc(execution_id, raw)
        upscale = self._upscales.get(execution_id)
        if upscale is None or raw.get("status") != "completed":
            return self._normalize(execution_id, raw)
        job_id, expected = upscale
        if expected is None:
            raise ProviderError("Upscale receipt unavailable; reconcile without replay")
        try:
            item = output_item(raw, expected, job_id)
        except (ValueError, TypeError, KeyError):
            return self._invalid_upscale()
        with AssetFiles(self.client.settings.output_dir, job_id) as files:
            data = files.read("000.png", 64 * 1024**2)
        if data is None:
            # Transport failures remain retrievable observation errors, never a replay.
            try:
                data = await self.client.download(item)
            except OutputPayloadInvalid:
                return self._invalid_upscale()
        try:
            async with asyncio.timeout(30):
                verified = await asyncio.to_thread(verified_image, data, expected)
            receipt = self._upscale_receipts.read(job_id + ".json")
            if receipt is None or receipt.get("expected") != expected:
                raise ProviderError("Upscale receipt unavailable; reconcile without replay")
            if receipt.get("output") is not None and receipt["output"] != verified:
                raise ValueError("Upscale verified output changed")
        except (ValueError, TimeoutError):
            return self._invalid_upscale()
        with AssetFiles(self.client.settings.output_dir, job_id) as files:
            if files.size("000.png") is None:
                files.write("000.png", data, replace=False)
            fd = os.open("000.png", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=files.fd)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        self._upscale_receipts.write(job_id + ".json", {**receipt, "output": verified})
        snapshot = self._normalize(execution_id, raw)
        return JobSnapshot(
            status=snapshot.status,
            outputs=snapshot.outputs,
            metadata={
                **snapshot.metadata,
                "result_validation": "passed",
                "image_upscale": verified,
            },
        )

    @staticmethod
    def _invalid_upscale():
        return JobSnapshot(
            status="failed",
            error={"code": "upscale_output_invalid"},
            metadata={"provider_status": "completed", "result_validation": "failed"},
        )

    def _release_inputs(self, execution_id, raw):
        if self.input_copies is not None:
            try:
                self.input_copies.observe(execution_id, raw.get("status"))
            except (OSError, ValueError):
                # A storage fault must not erase a known provider outcome. The durable
                # charge remains until bounded cleanup succeeds on a later observation.
                logger.warning("ComfyUI input cleanup deferred; reconcile storage")

    @staticmethod
    def _owned_observation(raw):
        """Status only; old identities never restore output publication authority."""
        status = raw.get("status")
        supported = raw.get("cancel_supported")
        if status not in STATUSES or (supported is not None and type(supported) is not bool):
            raise ProviderError("ComfyUI returned an invalid owned execution observation")
        return JobSnapshot(
            status=status,
            metadata={"cancel_supported": supported} if supported is not None else {},
        )

    async def inspect_owned(self, execution_id: str) -> JobSnapshot:
        raw = await self.client.inspect(execution_id)
        self._release_inputs(execution_id, raw)
        return self._owned_observation(raw)

    async def cancel_owned(self, execution_id: str) -> JobSnapshot:
        raw = await self.client.cancel(execution_id)
        self._release_inputs(execution_id, raw)
        return self._owned_observation(raw)

    async def materialize(self, execution_id: str, output_id: str) -> bytes:
        if execution_id in self._post_runs:
            job_id, _recipe, receipt = self._post_receipt(execution_id)
            if output_id != "000":
                raise ProviderError("Unknown postprocess output")
            with AssetFiles(self.client.settings.output_dir, job_id, create=False) as files:
                data = files.read("000.mp4", post.MAX_VIDEO_INPUT_BYTES)
            expected = receipt.get("output", {}).get("sha256")
            if data is None or hashlib.sha256(data).hexdigest() != expected:
                raise ProviderError("Verified postprocess output unavailable")
            return data
        if execution_id in self._seedvc_runs:
            job_id, _recipe, receipt = self._seedvc_receipt(execution_id)
            if output_id != "000":
                raise ProviderError("Unknown SeedVC output")
            with AssetFiles(self.client.settings.output_dir, job_id, create=False) as files:
                data = files.read("000.wav", MAX_OUTPUT_BYTES)
            if data is None or hashlib.sha256(data).hexdigest() != receipt.get("output", {}).get(
                "sha256"
            ):
                raise ProviderError("Verified SeedVC output unavailable")
            return data
        if execution_id in self._upscales:
            job_id, expected = self._upscales[execution_id]
            if expected is None or output_id != "000":
                raise ProviderError("Unverified upscale output")
            with AssetFiles(self.client.settings.output_dir, job_id, create=False) as files:
                data = files.read("000.png", 64 * 1024**2)
            receipt = self._upscale_receipts.read(job_id + ".json")
            if (
                data is None
                or receipt is None
                or verified_image(data, expected) != receipt.get("output")
            ):
                raise ProviderError("Upscale verified output changed or is unavailable")
            return data
        try:
            output = self._outputs[(execution_id, output_id)]
        except KeyError:
            raise ProviderError(
                "Unknown ComfyUI output; inspect the job before retrieval"
            ) from None
        data = await self.client.download(output)
        if execution_id in self._videos:
            await self._verify_video(execution_id, data)
        return data

    async def training_receipt(self, job_id, training):
        from ..lora_training import receipt

        async with asyncio.timeout(60):
            return await receipt(self.client, job_id, training)

    async def close(self) -> None:
        await self.client.close()

    async def stream_output(self, execution_id: str, output_id: str):
        from contextlib import aclosing

        if (
            execution_id in self._upscales
            or execution_id in self._post_runs
            or execution_id in self._seedvc_runs
        ):
            data = await self.materialize(execution_id, output_id)
            from ..transfers import CHUNK_BYTES

            for offset in range(0, len(data), CHUNK_BYTES):
                yield data[offset : offset + CHUNK_BYTES]
            return
        output = self._outputs.get((execution_id, output_id))
        if output is None:
            raise ProviderError("Unknown ComfyUI output; inspect before retrieval")
        async with aclosing(self.client.stream_output(output)) as stream:
            if execution_id not in self._videos:
                async for chunk in stream:
                    yield chunk
                return
            data = bytearray()
            async for chunk in stream:
                if len(data) + len(chunk) > VIDEO_BYTES:
                    raise ProviderError("Video exceeds the 64 MiB clip limit")
                data.extend(chunk)
        await self._verify_video(execution_id, data)
        from ..transfers import CHUNK_BYTES

        for offset in range(0, len(data), CHUNK_BYTES):
            yield bytes(data[offset : offset + CHUNK_BYTES])

    async def _verify_video(self, execution_id, data):
        try:
            async with asyncio.timeout(30):
                await asyncio.to_thread(verify_mp4, data, self._videos[execution_id][1])
        except (ValueError, TimeoutError):
            raise ProviderError("MP4 output failed bounded decode/recipe verification") from None
