"""Fixed, owner-granted Studio profiles. No browser graph or command execution."""

import asyncio
import hashlib
import json
import os
import stat
from contextlib import ExitStack, contextmanager
from pathlib import Path
from uuid import uuid4

import av
from pydantic import Field

from . import declared_comfy, lora_training
from .contracts import ControllerError, Request
from .durable import Records
from .image_decode import decode_image
from .jobs import GenerationBusyError
from .planner import BATCH, COMPOSE, HEAR, PLAN, SING, Planner
from .providers.base import OutputPayloadInvalid, SubmissionRejected, execution_identity

MIB = 1024**2
MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}
TERMINAL = {"completed", "failed", "cancelled"}


class MusicOptions(Request):
    rank: int = Field(default=2, ge=1, le=8)
    steps: int = Field(default=96, ge=1, le=1000)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    seconds: int = Field(default=8, ge=2, le=20)
    allow_missing: list[bool] = Field(min_length=1, max_length=100)


@contextmanager
def pinned(root, entry, limit):
    path = entry["path"]
    parts = path.split("/")
    if (
        len(parts) > 2
        or (len(parts) == 2 and parts[0] not in ("Tracks", "Lyrics"))
        or any(not p or p.startswith(".") or "\\" in p or "\x00" in p for p in parts)
    ):
        raise ValueError("Invalid training path")
    with ExitStack() as stack:
        directory = None
        for part in (root, *parts[:-1]):
            directory = os.open(
                part, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY, dir_fd=directory
            )
            stack.callback(os.close, directory)
        fd = os.open(parts[-1], os.O_NOFOLLOW | os.O_NONBLOCK | os.O_RDONLY, dir_fd=directory)
        stream = stack.enter_context(os.fdopen(fd, "rb"))
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or not 0 < info.st_size <= limit
            or info.st_size != entry["size_bytes"]
        ):
            raise ValueError("Invalid source size")
        if "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
            raise ValueError("Source changed")
        stream.seek(0)
        yield stream
        if info.st_ctime_ns != os.fstat(fd).st_ctime_ns:
            raise ValueError("Source changed")


def image_data(root, source, crop):
    entry = source["media"]
    ext = Path(entry["path"]).suffix.lower()
    with pinned(root, entry, 8 * MIB) as stream:
        data = stream.read(8 * MIB + 1)
    mime = MIME[ext]
    size = decode_image(data, mime)
    if crop.x + crop.side > size["width"] or crop.y + crop.side > size["height"]:
        raise ValueError("Invalid crop")
    return data, mime, ".jpg" if ext == ".jpeg" else ext


def excerpt(stream, suffix, seconds, seed):
    """Decode a deterministic stereo window. Only explicit audio demuxers are allowed."""
    fmt = {".wav": "wav", ".flac": "flac", ".mp3": "mp3"}[suffix]
    with av.open(stream, format=fmt, options={"protocol_whitelist": "pipe"}) as container:
        audio = container.streams.audio[0]
        duration = float(audio.duration * audio.time_base) if audio.duration else 0
        if not seconds <= duration <= 3600:
            raise ValueError("Invalid duration")
        offset = (duration - seconds) * ((seed * 2654435761 % 2**32) / 2**32)
        container.seek(int(offset / audio.time_base), stream=audio)
        converter = av.AudioResampler(format="s16", layout="stereo", rate=48000)
        pcm = bytearray()
        goal = seconds * 48000 * 4
        for i, frame in enumerate(container.decode(audio)):
            if i > 10000:
                raise ValueError("Decode budget exceeded")
            for chunk in converter.resample(frame):
                pcm.extend(bytes(chunk.planes[0])[: chunk.samples * 4])
            if len(pcm) >= goal:
                return bytes(pcm[:goal])
        if len(pcm) >= goal - 4800:
            return bytes(pcm[:goal]).ljust(goal, b"\0")
        raise ValueError("Short audio")


def stage_music(root, sources, options, job):
    parent = Path(os.environ["FLAMORIS_YUE2_TRAIN_STAGE"])
    if not parent.is_absolute() or not parent.is_dir() or parent.is_symlink():
        raise ValueError("Missing stage")
    if sum(1 for p in parent.iterdir() if p.is_dir()) >= 64:
        raise ValueError("Review retained training windows before staging more")
    stage = parent / job
    stage.mkdir(mode=0o750)
    rows = []
    for i, source in enumerate(sources):
        if not options.allow_missing[i] and not {"style", "lyrics"} <= source.keys():
            raise ValueError("Missing metadata")
        row = {}
        for role in ("style", "lyrics", "notes"):
            if role in source:
                with pinned(root, source[role], MIB) as stream:
                    value = stream.read(MIB + 1).decode("utf-8-sig").strip()
                if role != "notes":
                    if not 0 < len(value) <= 16384:
                        raise ValueError("Invalid metadata")
                    row[role] = value
        media = source["media"]
        with pinned(root, media, 1024 * MIB) as stream:
            pcm = excerpt(
                stream, Path(media["path"]).suffix.lower(), options.seconds, options.seed + i
            )
        (stage / f"{i}.pcm").write_bytes(pcm)
        rows.append({**row, "sha256": hashlib.sha256(pcm).hexdigest()})
    raw = json.dumps({"seconds": options.seconds, "rows": rows}, ensure_ascii=False).encode()
    (stage / "dataset.json").write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def music_graph(checkpoint, job, digest, options):
    # Reuse the reviewed optimizer contract while replacing the image-only branches.
    base, _ = lora_training.compile_sheet(
        dict(
            checkpoint=checkpoint,
            preview="sample",
            crops=[dict(x=0, y=0, side=32, caption="sample")],
        )
    )
    graph = {k: base[k] for k in ("1", "7", "8")}
    graph["2"] = {
        "class_type": "FlamorisYuE2Dataset",
        "inputs": {"clip": ["1", 1], "vae": ["1", 2], "job": job, "digest": digest},
    }
    graph["7"]["inputs"].update(
        latents=["2", 0],
        positive=["2", 1],
        rank=options.rank,
        steps=options.steps,
        seed=options.seed,
    )
    graph["8"]["inputs"]["prefix"] = lora_training.weight_prefix(job)
    return graph


def grant(owner, dataset):
    config = json.loads(os.environ.get("FLAMORIS_STUDIO_TRAINING", "{}"))
    policy = config.get(owner, {}).get(dataset)
    if not policy or not Path(policy["path"]).is_absolute():
        raise ControllerError("forbidden")
    return policy


async def prepare(controller, policy, record, job):
    root = Path(policy["path"])
    sources = record["sources"]
    params = record["parameters"]
    client = controller.client
    allowed = set(controller.settings.declared_comfy_nodes)
    if (
        not sources
        or len(sources) > 100
        or sum(s["media"]["size_bytes"] for s in sources) > 8192 * MIB
    ):
        raise ValueError("Dataset limit")
    if record["kind"] == "image":
        sheet = lora_training.Sheet.model_validate(params)
        if (
            sheet.existing_lora != "[None]"
            or sheet.checkpoint not in policy["checkpoints"]
            or [c.source for c in sheet.crops] != list(range(1, len(sources) + 1))
            or sum(s["media"]["size_bytes"] for s in sources) > 128 * MIB
        ):
            raise ValueError("Invalid training profile")
        controller.catalog.require("checkpoint", sheet.checkpoint)
        graph, decl = lora_training.compile_sheet(params)
        graph, decl = declared_comfy.validate(graph, decl, await client.object_info(graph), allowed)
        prompt = declared_comfy.render(graph, decl, {}, job_id=job)
        for i, (source, crop) in enumerate(zip(sources, sheet.crops, strict=True), 1):
            data, mime, ext = await asyncio.to_thread(image_data, root, source, crop)
            uploaded = await client.upload_input(data, mime, f"{job}-{i}{ext}")
            prompt[str(lora_training.source_node(i))]["inputs"]["image"] = uploaded
        return prompt
    options = MusicOptions.model_validate(params)
    if len(options.allow_missing) != len(sources) or not policy.get("yue2"):
        raise ValueError("YuE2 disabled")
    native = controller.providers.get("comfyui-music")
    await asyncio.to_thread(native._checkpoint, training=True)
    if not {"TrainLoraNode", "SaveLoRA", "CheckpointLoaderSimple"} <= allowed:
        raise ValueError("Training nodes not approved")
    graph = music_graph(native.config.checkpoint, job, "0" * 64, options)
    specs = await client.object_info(graph)
    if specs["FlamorisYuE2Dataset"]["output"] != ["LATENT", "CONDITIONING"]:
        raise ValueError("Invalid dataset node")
    digest = await asyncio.to_thread(stage_music, root, sources, options, job)
    graph["2"]["inputs"]["digest"] = digest
    return graph


class Training(Planner):
    def __init__(self, controller):
        self.controller = controller
        self.jobs = controller.jobs
        self.records = Records(controller.settings.output_dir, "studio-training-v1")
        self.lock = asyncio.Lock()

    def read(self, key):
        return self.records.read(key + ".json")

    def save(self, row):
        self.records.write(row["id"] + ".json", row)

    @staticmethod
    def public(row):
        return {
            k: row[k]
            for k in ("id", "job_id", "status", "output", "sha256", "reason", "tracks", "abc")
            if k in row
        }

    async def invoke(self, owner, request_id, manifest=None):
        async with self.lock:
            row = self.read(request_id)
            if row:
                if row["owner"] != owner:
                    raise ControllerError("forbidden")
                if (
                    not manifest
                    and self.jobs.training_id == request_id
                    and row["status"] not in TERMINAL
                ):
                    await self.refresh_locked()
                    row = self.read(request_id)
                return self.public(row)
            if manifest is None:
                return {"id": request_id, "status": "not_started"}
            digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
            if digest != request_id or manifest["owner"] != owner or manifest["schema"] != 1:
                raise ValueError("Invalid manifest")
            policy = grant(owner, manifest["dataset"])
            if policy["kind"] != manifest["kind"] or policy["kind"] not in {"image", "music"}:
                raise ControllerError("forbidden")
            profile = manifest.get("profile", "")
            if profile in {BATCH, PLAN, COMPOSE, SING, HEAR} and (
                policy["kind"] != "music" or policy.get("planner") is not True
            ):
                raise ControllerError("forbidden")
            if profile in (SING, HEAR) and policy.get("singing") is not True:
                raise ControllerError("forbidden")
            if profile == BATCH:
                sources = manifest["sources"]
                if (
                    not 1 <= len(sources) <= 100
                    or sum(s["media"]["size_bytes"] for s in sources) > 8192 * MIB
                ):
                    raise ValueError("Invalid batch")
            job = uuid4().hex
            row = dict(id=request_id, owner=owner, job_id=job, status="preparing")
            row.update(profile=profile, dataset=manifest["dataset"])
            if profile == BATCH:
                row.update(
                    sources=sources, tracks=["waiting"] * len(sources), cursor=0, status="running"
                )
            async with self.jobs._submit_lock:
                if self.jobs._active_job():
                    raise GenerationBusyError("Generation busy")
                self.save(row)
                self.jobs.reserve_training(request_id)
            if profile == BATCH:
                return await self.advance(row)
            try:
                if profile in {PLAN, COMPOSE, SING, HEAR}:
                    prompt, row["model"] = await self.planner_graph(manifest, job, policy)
                else:
                    prompt = await prepare(self.controller, policy, manifest, job)
                running, pending = await self.controller.client.queue()
                if running or pending:
                    return await self.finish(row, "failed", "provider_busy")
                row["status"] = "unknown"
                if profile == HEAR:
                    row["preview"] = manifest["parameters"]
                if profile not in (COMPOSE, HEAR):
                    row.update(
                        rank=prompt["7"]["inputs"]["rank"], steps=prompt["7"]["inputs"]["steps"]
                    )
                self.save(row)
            except Exception:
                return await self.finish(row, "failed", "preflight")
            try:
                execution = await self.controller.client.submit(prompt, job)
                row.update(execution=execution_identity(execution), status="queued")
                self.save(row)
            except SubmissionRejected:
                return await self.finish(row, "failed", "rejected")
            except Exception:
                return self.public(self.read(request_id))
            return self.public(row)

    async def finish(self, row, status, reason=None):
        row["status"] = status
        if reason:
            row["reason"] = reason
        self.save(row)
        async with self.jobs._submit_lock:
            self.jobs.release_training(row["id"])
        return self.public(row)

    async def refresh(self):
        if self.jobs.training_id and not self.lock.locked():
            async with self.lock:
                await self.refresh_locked()

    async def refresh_locked(self):
        key = self.jobs.training_id
        if not key:
            return
        row = self.read(key)
        if row["status"] in TERMINAL:
            await self.finish(row, row["status"])
            return
        if row.get("profile") == BATCH:
            await self.advance(row)
            return
        if row["status"] == "preparing":
            await self.finish(row, "failed", "interrupted_before_submit")
            return
        if not row.get("execution"):
            return
        client = self.controller.client
        status = (await client.inspect(row["execution"], weights_only=True))["status"]
        if status == "completed" and row.get("profile") == HEAR:
            try:
                row["audio_digest"] = hashlib.sha256(await self.audition(row)).hexdigest()
            except (KeyError, ValueError, OutputPayloadInvalid):
                await self.finish(row, "failed", "invalid_audio")
                return
        elif status == "completed" and row.get("profile") == COMPOSE:
            try:
                row["abc"] = await self.composition_result(row)
            except (KeyError, ValueError):
                await self.finish(row, "failed", "invalid_score")
                return
        elif status == "completed":
            try:
                async with asyncio.timeout(90):
                    result = await lora_training.receipt(client, row["job_id"], row)
            except ValueError:
                await self.finish(row, "failed", "invalid_weights")
                return
            row.update(output=result["output"], sha256=result["sha256"])
        if status in TERMINAL:
            await self.finish(row, status)
        elif row["status"] != status:
            row["status"] = status
            self.save(row)
