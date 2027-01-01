"""Native ComfyUI music adapter under the existing JobStore admission authority."""

import asyncio
import hashlib
import json
import os
import time
from urllib.parse import quote

import httpx

from ..asset_files import AssetFiles
from ..durable import Records
from ..workflows import decode_recipe
from ..yue2_native import NODES, PROVIDER, NativeMusicRecipe
from ..yue2_native_comfy import (
    MAX_BYTES,
    build_native_music_prompt,
    completed_outputs,
    decode_native_music_flac,
    node_manifest,
    validate_native_music_nodes,
)
from ..yue2_native_parameters import NativeYuE2Parameters
from .base import (
    JobSnapshot,
    OutputPayloadInvalid,
    OutputRole,
    ProviderError,
    ProviderHealth,
    ProviderJob,
    ProviderOutput,
    SubmissionRejected,
)


class NativeMusicProvider:
    provider_id = PROVIDER

    def __init__(self, client, catalog, config):
        self.client, self.catalog, self.config = client, catalog, config
        self.records = Records(client.settings.output_dir, "yue2-native-receipts")
        self.runs = {}

    async def health(self):
        health = await self.client.health()
        return ProviderHealth(
            health.get("available") is True,
            {"qualification": "configured-comfy-contract", "runtime_verified": False},
        )

    async def close(self):
        pass  # The existing ComfyUI provider owns the shared client lifetime.

    def restore_native_music(self, recipe, job_id, execution_id):
        if not isinstance(recipe, NativeMusicRecipe):
            return
        record = self.records.read(job_id + ".json")
        if (
            not record
            or record.get("execution_id") != execution_id
            or record.get("recipe") != recipe.model_dump(mode="json")
            or recipe.profile_digest != self.config.digest
        ):
            raise ValueError("Native Music receipt requires reconciliation")
        self.runs[execution_id] = (job_id, recipe)

    def _checkpoint(self, *, training=False):
        self.catalog.require("checkpoint", self.config.checkpoint)
        candidates = []
        for root in self.client.settings.roots("checkpoint"):
            root = root.resolve()
            path = (root / self.config.checkpoint).resolve()
            if path.is_relative_to(root) and path.is_file():
                candidates.append(path)
        if len(candidates) != 1:
            raise ValueError("Native Music checkpoint is missing or ambiguous")
        fd = os.open(candidates[0], os.O_RDONLY | os.O_NOFOLLOW)
        try:
            before = os.fstat(fd)
            if training:
                length = int.from_bytes(os.pread(fd, 8, 0), "little")
                if not 0 < length <= 32 * 1024**2:
                    raise ValueError("Expected a native YuE2 checkpoint")
                header = json.loads(os.pread(fd, length, 8))
                if not any(key.startswith("vae.encoder.") for key in header):
                    raise ValueError("YuE2 training requires an audio encoder")
            digest = hashlib.sha256()
            total = 0
            deadline = time.monotonic() + 60
            if not 0 < before.st_size <= 16 * 1024**3:
                raise ValueError("Native Music checkpoint exceeds bound")
            while chunk := os.read(fd, 1024**2):
                total += len(chunk)
                if total > before.st_size or time.monotonic() > deadline:
                    raise ValueError("Native Music checkpoint verification exceeds bound")
                digest.update(chunk)
            after = os.fstat(fd)
            current = candidates[0].stat()

            def identity(st):
                return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)

            if (
                identity(before) != identity(after)
                or identity(after) != identity(current)
                or total != before.st_size
                or digest.hexdigest() != self.config.checkpoint_sha256
            ):
                raise ValueError("Native Music checkpoint approval changed")
        finally:
            os.close(fd)

    async def submit(self, request, job_id):
        recipe = request.payload
        stage = "recipe"
        try:
            if not isinstance(recipe, NativeMusicRecipe) or request.operation != recipe.operation:
                raise ValueError("Invalid native Music route")
            prompt = build_native_music_prompt(recipe, self.config, job_id)
            # Pin all nine approved node identities even for composition-only/off paths.
            prototype = NativeMusicRecipe(
                template="music-native-generate",
                profile_digest=self.config.digest,
                parameters=NativeYuE2Parameters.model_validate(
                    {
                        "style": "node qualification",
                        "semantic": {"max_duration": min(30, self.config.max_duration)},
                        "acoustic": {"steps": min(32, self.config.max_steps)},
                    }
                ),
            )
            full = build_native_music_prompt(prototype, self.config, job_id)
            stage = "node_approval"
            if not NODES <= set(self.client.settings.declared_comfy_nodes):
                raise ValueError("Native Music nodes are not approved")
            stage = "node_specification"
            specs = await self.client.object_info(full)
            stage = "node_interface"
            validate_native_music_nodes(specs, full)
            validate_native_music_nodes(
                {cls: specs[cls] for cls in {n["class_type"] for n in prompt.values()}}, prompt
            )
            stage = "node_manifest"
            if node_manifest(specs) != self.config.node_manifest:
                raise ValueError("Native Music node manifest changed")
            stage = "checkpoint"
            await asyncio.to_thread(self._checkpoint)
            stage = "queue"
            running, pending = await self.client.queue()
            if running or pending:
                raise ValueError("ComfyUI is busy")
        except (ValueError, ProviderError, TimeoutError, OSError) as error:
            raise SubmissionRejected(f"Native Music preflight rejected ({stage})") from error
        # The JobStore reservation already exists. Pre-submit and accepted receipts
        # preserve crash/ack uncertainty; this adapter never retries POST.
        record = {"job_id": job_id, "recipe": recipe.model_dump(mode="json"), "execution_id": None}
        self.records.write(job_id + ".json", record)
        execution_id = await self.client.submit(prompt, job_id)
        self.records.write(job_id + ".json", {**record, "execution_id": execution_id})
        self.runs[execution_id] = (job_id, recipe)
        return ProviderJob(execution_id)

    async def _history(self, execution_id):
        try:
            async with self.client.http.stream(
                "GET", "history/" + quote(execution_id, safe="")
            ) as response:
                response.raise_for_status()
                raw = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(raw) + len(chunk) > 512 * 1024:
                        raise ValueError("Native Music history exceeds bound")
                    raw.extend(chunk)
            data = decode_recipe(bytes(raw))
            if type(data) is not dict:
                raise ValueError("Invalid native Music history")
            return data
        except (httpx.HTTPError, ValueError):
            raise ProviderError("Native Music observation unavailable; do not replay") from None

    def _record(self, execution_id):
        if execution_id not in self.runs:
            raise ProviderError("Unknown native Music execution")
        job_id, recipe = self.runs[execution_id]
        record = self.records.read(job_id + ".json")
        if (
            not record
            or record.get("execution_id") != execution_id
            or record.get("recipe") != recipe.model_dump(mode="json")
        ):
            raise ProviderError("Native Music receipt changed; reconcile without replay")
        return job_id, recipe, record

    def _cached(self, job_id, record):
        outputs = []
        with AssetFiles(self.client.settings.output_dir, job_id, create=False) as files:
            for output in record["outputs"]:
                data = files.read(output["filename"], MAX_BYTES)
                if data is None or hashlib.sha256(data).hexdigest() != output["sha256"]:
                    raise ProviderError("Native Music retained output changed")
                role = output["role"]
                outputs.append(
                    ProviderOutput(
                        role,
                        output["filename"],
                        output["media_kind"],
                        output["mime_type"],
                        OutputRole(role, role),
                    )
                )
        return JobSnapshot(
            status="completed", outputs=tuple(outputs), metadata={"result_validation": "passed"}
        )

    async def inspect(self, execution_id):
        job_id, recipe, record = self._record(execution_id)
        if "outputs" in record:
            return self._cached(job_id, record)
        running, pending = await self.client.queue()
        history = await self._history(execution_id)
        item = history.get(execution_id)
        if item is None:
            return JobSnapshot(
                status="running"
                if execution_id in running
                else "queued"
                if execution_id in pending
                else "unknown"
            )
        try:
            status = item["status"]
            messages = status.get("messages", [])
            if type(messages) is not list or any(
                type(m) is not list or not m or type(m[0]) is not str for m in messages
            ):
                raise ValueError("Invalid native Music terminal status")
            events = {m[0] for m in messages}
            if "execution_interrupted" in events:
                return JobSnapshot(status="cancelled")
            if "execution_error" in events or status.get("status_str") == "error":
                return JobSnapshot(status="failed", error={"code": "native_music_execution_error"})
            if status.get("completed") is not True or status.get("status_str") != "success":
                return JobSnapshot(status="unknown")
            score, seconds, audio = completed_outputs(item, recipe, job_id)
        except (ValueError, TypeError, KeyError):
            return JobSnapshot(status="failed", error={"code": "native_music_output_invalid"})
        payloads = []
        if score:
            payloads.append(("score", "score.abc", "score", "text/vnd.abc", score.encode()))
        if audio is not None:
            # Transport failures remain retrievable; no replay and no false terminal failure.
            try:
                flac = await self.client.download(audio)
            except OutputPayloadInvalid:
                return JobSnapshot(status="failed", error={"code": "native_music_audio_invalid"})
            try:
                async with asyncio.timeout(30):
                    wav = await asyncio.to_thread(decode_native_music_flac, flac, seconds)
            except (ValueError, TimeoutError):
                return JobSnapshot(status="failed", error={"code": "native_music_audio_invalid"})
            payloads.insert(0, ("audio", "music.wav", "audio", "audio/wav", wav))
        metadata = json.dumps(
            {
                "profile_digest": recipe.profile_digest,
                "request": recipe.model_dump(mode="json"),
                "actual_seconds": seconds,
                "score_sha256": hashlib.sha256(score.encode()).hexdigest() if score else None,
            },
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
        payloads.append(("metadata", "request.json", "metadata", "application/json", metadata))
        outputs = []
        with AssetFiles(self.client.settings.output_dir, job_id) as files:
            for role, name, kind, mime, data in payloads:
                existing = files.read(name, MAX_BYTES)
                if existing is not None and existing != data:
                    raise ProviderError("Native Music output changed during retry")
                if existing is None:
                    files.write(name, data, replace=False)
                fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=files.fd)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
                outputs.append(
                    {
                        "role": role,
                        "filename": name,
                        "media_kind": kind,
                        "mime_type": mime,
                        "sha256": hashlib.sha256(data).hexdigest(),
                    }
                )
            os.fsync(files.fd)
            os.fsync(files.root_fd)
        # Confirm artifact durability before publishing the terminal receipt. Uncertain commit must
        # retain the same reservation; the owning JobStore decides terminal release.
        self.records.write(job_id + ".json", {**record, "outputs": outputs})
        return self._cached(job_id, {**record, "outputs": outputs})

    async def cancel(self, execution_id):
        snapshot = await self.inspect(execution_id)
        if snapshot.status == "queued":
            await self.client._request("POST", "queue", json={"delete": [execution_id]})
        elif snapshot.status == "running" and self.client.settings.targeted_interrupt:
            await self.client._request("POST", "interrupt", json={"prompt_id": execution_id})
        return await self.inspect(execution_id)  # Only terminal history releases admission.

    async def materialize(self, execution_id, output_id):
        job_id, _recipe, record = self._record(execution_id)
        if "outputs" not in record:
            if (await self.inspect(execution_id)).status != "completed":
                raise ProviderError("Native Music output is not complete")
            job_id, _recipe, record = self._record(execution_id)
        self._cached(job_id, record)
        output = next((o for o in record["outputs"] if o["role"] == output_id), None)
        if output is None:
            raise ProviderError("Unknown native Music output")
        with AssetFiles(self.client.settings.output_dir, job_id, create=False) as files:
            return files.read(output["filename"], MAX_BYTES)

    async def stream_output(self, execution_id, output_id):
        from ..transfers import CHUNK_BYTES

        data = await self.materialize(execution_id, output_id)
        for offset in range(0, len(data), CHUNK_BYTES):
            yield data[offset : offset + CHUNK_BYTES]
