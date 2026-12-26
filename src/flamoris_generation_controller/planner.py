"""Studio-only full-track transcription, planner training and adapted composition."""

import asyncio
import hashlib
import io
import json
import os
import wave
from pathlib import Path

import av
from pydantic import Field

from .contracts import AssetContent, ControllerError, Digest, Request
from .lora_training import weight_prefix
from .music_score import validate_abc_text
from .providers.base import ProviderError, SubmissionRejected, SubmissionUnknown
from .yue2_native import NativeMusicRecipe
from .yue2_native_comfy import (
    build_native_music_prompt,
    completed_outputs,
    decode_native_music_flac,
)

SING = "yue2-singing-v1"
HEAR = "yue2-audition-v1"
BATCH = "sheetsage2-batch-v1"
PLAN = "yue2-planner-v1"
COMPOSE = "yue2-compose-v1"


class Selection(Request):
    index: int = Field(ge=0, le=99)
    abc: str | None = Field(default=None, max_length=32768)
    style: str | None = Field(default=None, max_length=1024)
    lyrics: str | None = Field(default=None, max_length=4096)


class Options(Request):
    parent: Digest
    items: list[Selection] = Field(min_length=1, max_length=100)
    rank: int = Field(ge=1, le=16)
    steps: int = Field(ge=1, le=1000)
    seed: int = Field(ge=0, le=2**32 - 1)
    context: int = Field(ge=512, le=8192)


class Compose(Request):
    parent: Digest
    style: str = Field(min_length=1, max_length=1024)
    lyrics: str = Field(max_length=4096)
    seed: int = Field(ge=0, le=2**32 - 1)
    strength: float = Field(ge=0, le=1.5, allow_inf_nan=False)


class Audition(Compose):
    abc: str = Field(min_length=1, max_length=32768)
    lyrics: str = Field(min_length=1, max_length=4096)
    seconds: int = Field(ge=8, le=30)


def audition_recipe(params, digest):
    opts = Audition.model_validate(params)
    return NativeMusicRecipe(
        template="music-native-generate",
        profile_digest=digest,
        parameters=dict(
            style=opts.style,
            lyrics=opts.lyrics,
            score_source="provided",
            abc=opts.abc,
            semantic=dict(seed=opts.seed, max_duration=float(opts.seconds)),
            acoustic=dict(seed=opts.seed),
        ),
    )


def full_wav(root, entry):
    from .studio_lora import MIB, pinned

    fmt = {".wav": "wav", ".mp3": "mp3", ".flac": "flac"}[Path(entry["path"]).suffix.lower()]
    output = io.BytesIO()
    with (
        pinned(root, entry, 1024 * MIB) as source,
        av.open(source, format=fmt, options={"protocol_whitelist": "pipe"}) as media,
        wave.open(output, "wb") as wav,
    ):
        wav.setparams((1, 2, 24000, 0, "NONE", ""))
        converter = av.AudioResampler(format="s16", layout="mono", rate=24000)

        def emit(frame):
            for chunk in converter.resample(frame):
                if wav.tell() + chunk.samples > 600 * 24000:
                    raise ValueError("Track longer than 600 seconds")
                wav.writeframesraw(bytes(chunk.planes[0])[: chunk.samples * 2])

        for i, frame in enumerate(media.decode(media.streams.audio[0])):
            if i > 100000:
                raise ValueError("Decode limit")
            emit(frame)
        emit(None)
    return output.getvalue()


def material(root, source):
    from .studio_lora import MIB, pinned

    result = {"style": "", "lyrics": ""}
    for role in result:
        if role in source:
            with pinned(root, source[role], MIB) as f:
                result[role] = f.read(MIB + 1).decode("utf-8-sig").strip()
    return result


def stage_scores(job, rows, audio=None):
    parent = Path(os.environ["FLAMORIS_YUE2_TRAIN_STAGE"])
    if (
        not parent.is_absolute()
        or parent.is_symlink()
        or not parent.is_dir()
        or sum(p.is_dir() for p in parent.iterdir()) >= 64
    ):
        raise ValueError("Stage unavailable")
    folder = parent / job
    folder.mkdir(mode=0o750)
    if audio:
        root, sources = audio
        for i, (source, row) in enumerate(zip(sources, rows, strict=True)):
            if not row["lyrics"].strip():
                raise ValueError("Missing singing lyrics")
            data = full_wav(root, source["media"])
            row["audio_sha256"] = hashlib.sha256(data).hexdigest()
            (folder / f"{i}.wav").write_bytes(data)
    raw = json.dumps({"rows": rows}, ensure_ascii=False).encode()
    if len(raw) > 16 * 1024**2:
        raise ValueError("Score set too large")
    (folder / "dataset.json").write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


class Planner:
    def score(self, owner, request_id, index):
        row = self.read(request_id)
        if (
            not row
            or row["owner"] != owner
            or row.get("profile") != BATCH
            or index >= len(row["tracks"])
            or row["tracks"][index] != "ready"
        ):
            raise ControllerError("forbidden")
        from .studio_lora import grant

        policy = grant(owner, row["dataset"])
        if policy["kind"] != "music" or policy.get("planner") is not True:
            raise ControllerError("forbidden")
        return self.records.read(f"{request_id}-{index}.json")

    async def advance(self, row):
        from .studio_lora import grant

        try:
            policy = grant(row["owner"], row["dataset"])
            if policy["kind"] != "music" or policy.get("planner") is not True:
                raise ValueError
            provider = self.controller.providers.get("sheetsage2")
        except (ControllerError, ValueError, KeyError):
            if row.get("execution"):
                try:
                    provider = self.controller.providers.get("sheetsage2")
                    state = await provider.inspect(row["execution"])
                    if state.status not in ("completed", "cancelled", "failed"):
                        return self.public(row)
                except (ProviderError, ValueError):
                    return self.public(row)
            return await self.finish(row, "failed", "preflight")
        i = row["cursor"]
        if row.get("execution"):
            snapshot = await provider.inspect(row["execution"])
            if snapshot.status not in ("failed", "cancelled", "completed"):
                row["status"] = snapshot.status
                self.save(row)
                return self.public(row)
            row["tracks"][i] = "failed"
            if snapshot.status == "completed":
                try:
                    score = (
                        (await provider.materialize(row["execution"], "score"))
                        .decode("utf-8-sig")
                        .replace("\r\n", "\n")
                    )
                    self.records.write(
                        f"{row['id']}-{i}.json", {"abc": validate_abc_text(score), **row["text"]}
                    )
                    row["tracks"][i] = "ready"
                except (ValueError, OSError, ProviderError):
                    pass
            row.pop("execution")
            row["status"] = "running"
            row.pop("text")
            i += 1
            row["cursor"] = i
            self.save(row)
        if i == len(row["tracks"]):
            return await self.finish(row, "completed" if "ready" in row["tracks"] else "failed")
        if row["status"] == "unknown":
            return self.public(row)
        source = row["sources"][i]
        try:
            root = Path(policy["path"])
            row["text"] = await asyncio.to_thread(material, root, source)
            if len(row["text"]["style"]) > 1024 or len(row["text"]["lyrics"]) > 4096:
                raise ValueError("Text bound")
            wav = await asyncio.to_thread(full_wav, root, source["media"])
        except (ValueError, KeyError, OSError, IndexError, av.error.FFmpegError):
            row["tracks"][i] = "invalid_source"
            row["cursor"] += 1
            self.save(row)
            return self.public(row)
        # Persist an uncertainty fence before entering the subprocess boundary.
        row.update(status="unknown")
        self.save(row)
        try:
            ack = await provider.submit_score(wav)
        except SubmissionUnknown:
            return self.public(row)
        except (SubmissionRejected, ValueError, OSError):
            row["tracks"][i:] = ["failed"] * (len(row["tracks"]) - i)
            if "ready" in row["tracks"]:
                return await self.finish(row, "completed", "preflight")
            return await self.finish(row, "failed", "preflight")
        row.update(status="running", execution=ack.execution_id)
        row["tracks"][i] = "running"
        self.save(row)
        return self.public(row)

    async def planner_graph(self, record, job, policy):
        profile = record["profile"]
        trainer = profile in (PLAN, SING)
        if profile in (SING, HEAR) and policy.get("singing") is not True:
            raise ControllerError("forbidden")
        opts = (Options if trainer else Audition if profile == HEAR else Compose).model_validate(
            record["parameters"]
        )
        parent = self.read(opts.parent)
        if (
            not parent
            or parent["owner"] != record["owner"]
            or parent.get("dataset") != record["dataset"]
            or parent["status"] != "completed"
            or parent.get("profile") != (BATCH if trainer else SING if profile == HEAR else PLAN)
            or policy.get("planner") is not True
            or record["kind"] != "music"
        ):
            raise ControllerError("forbidden")
        native = self.controller.providers.get("comfyui-music")
        await asyncio.to_thread(native._checkpoint)
        checkpoint = native.config.checkpoint
        if trainer:
            if opts.steps < len(opts.items) or len({s.index for s in opts.items}) != len(
                opts.items
            ):
                raise ValueError("Duplicate score")
            rows = []
            for item in opts.items:
                source = self.score(record["owner"], opts.parent, item.index)
                source.update(item.model_dump(exclude_none=True, exclude={"index"}))
                validate_abc_text(source["abc"])
                rows.append(source)
            if "SaveLoRA" not in self.controller.settings.declared_comfy_nodes:
                raise ValueError("SaveLoRA disabled")
            audio = None
            if profile == SING:
                audio = (Path(policy["path"]), [parent["sources"][s.index] for s in opts.items])
            digest = await asyncio.to_thread(stage_scores, job, rows, audio)
            graph = {
                "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": checkpoint}},
                "7": {
                    "class_type": "FlamorisTrainSinging" if audio else "FlamorisTrainPlanner",
                    "inputs": {
                        "clip": ["1", 1],
                        "job": job,
                        "digest": digest,
                        **opts.model_dump(exclude={"items", "parent"}),
                    },
                },
                "8": {
                    "class_type": "SaveLoRA",
                    "inputs": {"lora": ["7", 0], "steps": opts.steps, "prefix": weight_prefix(job)},
                },
            }
        else:
            if native.config.digest != parent["model"]:
                raise ValueError("Planner checkpoint changed")
            recipe = NativeMusicRecipe(
                template="music-compose",
                profile_digest=native.config.digest,
                parameters={
                    "style": opts.style,
                    "lyrics": opts.lyrics,
                    "mode": "full",
                    "composition": {"seed": opts.seed},
                },
            )
            if profile == HEAR:
                recipe = audition_recipe(record["parameters"], native.config.digest)
            graph = build_native_music_prompt(recipe, native.config, job)
            patch = "11" if profile == HEAR else "5"
            graph[patch] = {
                "class_type": "FlamorisApplyPlanner",
                "inputs": {
                    "clip": ["1", 1],
                    "job": parent["job_id"],
                    "digest": parent["sha256"],
                    "steps": parent["steps"],
                    "strength": opts.strength,
                },
            }
            graph["3" if profile == HEAR else "2"]["inputs"]["clip"] = [patch, 0]
        await self.controller.client.object_info(graph)
        return graph, native.config.digest

    async def composition_result(self, row):
        native = self.controller.providers.get("comfyui-music")
        item = (await native._history(row["execution"]))[row["execution"]]
        recipe = NativeMusicRecipe(
            template="music-compose",
            profile_digest=native.config.digest,
            parameters={"style": "validation"},
        )
        return completed_outputs(item, recipe, row["job_id"])[0]

    async def audition(self, row):
        native = self.controller.providers.get("comfyui-music")
        recipe = audition_recipe(row["preview"], row["model"])
        item = (await native._history(row["execution"]))[row["execution"]]
        _, seconds, audio = completed_outputs(item, recipe, row["job_id"])
        raw = await self.controller.client.download(audio)
        return await asyncio.to_thread(decode_native_music_flac, raw, seconds)

    async def audio(self, owner, request_id):
        from .studio_lora import grant

        row = self.read(request_id)
        if (
            not row
            or row["owner"] != owner
            or row.get("profile") != HEAR
            or row["status"] != "completed"
        ):
            raise ControllerError("forbidden")
        policy = grant(owner, row["dataset"])
        if (
            policy.get("singing") is not True
            or policy.get("planner") is not True
            or policy["kind"] != "music"
        ):
            raise ControllerError("forbidden")
        wav = await self.audition(row)
        if hashlib.sha256(wav).hexdigest() != row["audio_digest"]:
            raise ValueError("Preview changed")
        return AssetContent(wav, "audio/wav", "wav")
