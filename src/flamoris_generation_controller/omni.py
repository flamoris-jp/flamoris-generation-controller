"""Bounded Gemini Omni Flash video workflow using the shared paid transport."""

import asyncio
import base64
import contextlib
import io
import json
import re
from typing import Annotated, Literal

import av
import httpx
from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

from .asset_files import AssetFiles
from .durable import Records
from .nano import ENDPOINT, NanoProvider, _rejection
from .providers.base import JobSnapshot, OutputRole, ProviderOutput
from .video_input import validate_video_input

MODEL = "gemini-omni-1.2-flash"
RATES = {"360p": 23000, "720p": 70000, "1080p": 104000}
FILE_API = "https://generativelanguage.googleapis.com/v1beta/files/"
FILE_URI = re.compile(
    r"(?:https://generativelanguage\.googleapis\.com/v1beta/)?"
    r"files/([A-Za-z0-9_-]{1,128})(?::download(?:\?alt=media)?)?"
)
MP4_LIMIT = 64 * 1024**2
POLL_ATTEMPTS = 24
POLL_DELAY = 5


class OmniParameters(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    prompt: str = Field(min_length=1, max_length=4000, pattern=r"\S")
    aspect_ratio: Literal["16:9", "9:16"] = "16:9"
    resolution: Literal["360p", "720p", "1080p"] = "1080p"
    duration: int = Field(ge=3, le=15)
    mode: Literal[
        "text",
        "start",
        "frames",
        "references",
        "storyboard",
        "motion",
        "edit",
        "extend",
    ]
    references: list[Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]] = Field(
        default_factory=list, max_length=4
    )
    accept_google_charge: bool

    silent: bool = False

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        result = handler(self)
        if not self.silent:
            result.pop("silent", None)
        return result

    @model_validator(mode="after")
    def validate_mode(self):
        counts = {
            "text": (0,),
            "start": (1,),
            "frames": (2,),
            "references": (1, 2, 3, 4),
            "storyboard": (2, 3, 4),
            "motion": (1, 2, 3, 4),
            "edit": (1,),
            "extend": (1,),
        }
        if (
            not self.accept_google_charge
            or len(self.references) not in counts[self.mode]
            or (self.mode in ("frames", "storyboard", "extend") and self.duration > 10)
        ):
            raise ValueError("Check Gemini video mode, duration, references and payment consent")
        return self


class OmniRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    schema_version: Literal[17] = 17
    template: Literal["gemini-omni-1.2-flash"] = MODEL
    parameters: OmniParameters


def descriptor():
    return {
        "id": MODEL,
        "provider_id": "gemini-omni",
        "capability_id": "video.generate",
        "schema_version": 17,
        "model": MODEL,
        "external_paid": True,
        "estimated_output_micro_usd_per_second": RATES.copy(),
        "parameters": OmniParameters.model_json_schema(),
    }


def remux(data, silent):
    # Copy only declared streams, omitting container metadata and optional sound.
    buf = io.BytesIO()
    with (
        av.open(io.BytesIO(data), mode="r", format="mov") as source,
        av.open(buf, mode="w", format="mp4") as target,
    ):
        streams = {}
        for stream in source.streams:
            if stream.type == "video" or (not silent and stream.type == "audio"):
                streams[stream.index] = target.add_stream_from_template(stream)
                streams[stream.index].metadata.clear()
        for packet in source.demux():
            if packet.dts is not None and packet.stream.index in streams:
                packet.stream = streams[packet.stream.index]
                target.mux(packet)
    return buf.getvalue()


def validate_mp4(data, p):
    if not 12 <= len(data) <= MP4_LIMIT or data[4:8] != b"ftyp":
        raise ValueError("Expected a bounded MP4")
    width = {"360p": 640, "720p": 1280, "1080p": 1920}[p.resolution]
    size = (width, width * 9 // 16)
    if p.aspect_ratio == "9:16":
        size = size[::-1]
    with av.open(io.BytesIO(data), mode="r", format="mov") as container:
        video = list(container.streams.video)
        audio = list(container.streams.audio)
        if len(video) != 1 or len(audio) > 1 or len(container.streams) != 1 + len(audio):
            raise ValueError("Unexpected video streams")
        stream = video[0]
        duration = float((stream.duration or 0) * stream.time_base)
        expected = p.duration
        if p.mode == "extend" and p.duration <= duration <= p.duration + 10.25:
            expected = duration
        if (
            stream.codec_context.name != "h264"
            or (stream.width, stream.height) != size
            or not stream.average_rate
            or not 1 <= stream.average_rate <= 60
            or not stream.duration
            or abs(stream.duration * stream.time_base - expected) > 0.25
        ):
            raise ValueError("Unexpected video geometry or duration")
        if audio:
            codec = audio[0].codec_context
            if (
                codec.name != "aac"
                or codec.channels not in (1, 2)
                or not 8000 <= codec.sample_rate <= 48000
            ):
                raise ValueError("Unexpected audio format")
        frames = samples = 0
        for packet in container.demux():
            for frame in packet.decode():
                if packet.stream.index == stream.index:
                    frames += 1
                    if frames > 1220 or (frame.width, frame.height) != size:
                        raise ValueError("Unexpected frame data")
                else:
                    samples += frame.samples
                    if samples > 21 * 48000:
                        raise ValueError("Audio exceeds clip bounds")
        if abs(frames / stream.average_rate - expected) > 0.25:
            raise ValueError("Incomplete clip")
        if audio and abs(samples / codec.sample_rate - expected) > 0.5:
            raise ValueError("Audio duration mismatch")
    return data


async def _read_file_response(response, limit, *, accepted=(200,)):
    if (
        response.status_code not in accepted
        or response.headers.get("content-encoding", "identity") != "identity"
        or int(response.headers.get("content-length", "0")) > limit
    ):
        raise ValueError("Unexpected Gemini file response")
    data = bytearray()
    async for block in response.aiter_bytes():
        if len(data) + len(block) > limit:
            raise ValueError("Gemini file exceeds limit")
        data.extend(block)
    return bytes(data)


class OmniProvider(NanoProvider):
    provider_id = "gemini-omni"
    model = MODEL
    operation = "video.generate"
    recipe = OmniRecipe
    usage = "omni-usage"
    filename = "000.mp4"
    timeout = 600
    response_limit = 88 * 1024**2

    def __init__(self, settings, transport=None):
        super().__init__(settings, transport)
        self.receipts = Records(self.root, "omni-receipts", limit=4096)
        self.restored = {}
        self.stages = {}
        self.recovery = {}
        self.delivery_failures = {}

    def restore_omni(self, recipe, job_id, execution_id):
        if job_id != execution_id or not isinstance(recipe, self.recipe):
            raise ValueError("Invalid Omni recovery identity")
        self.restored[job_id] = recipe.parameters

    async def inspect(self, execution_id):
        state = await super().inspect(execution_id)
        if state.status == "running":
            return JobSnapshot(
                "running", metadata={"stage": self.stages.get(execution_id, "submit")}
            )
        if state.status == "unknown" and execution_id in self.recovery:
            params, due = self.recovery[execution_id]
            if asyncio.get_running_loop().time() < due:
                return state
            self.restored[execution_id] = params
            del self.recovery[execution_id]
        if state.status != "unknown" or execution_id not in self.restored:
            return state
        # Only the active journal can authorize a restart. Never repeat the paid POST.
        saved = self.receipts.read(execution_id + ".json")
        if saved and saved.get("local_wait_closed"):
            return JobSnapshot("cancelled", {"code": "omni_local_wait_closed"})
        if saved and saved.get("submitted") and not saved.get("id"):
            return JobSnapshot("unknown", {"code": "omni_unacknowledged"})
        if not saved or not saved.get("id"):
            return state
        params = self.restored.pop(execution_id)
        self.tasks[execution_id] = asyncio.create_task(
            self._run(execution_id, params, None, saved["id"])
        )
        return JobSnapshot("running", metadata={"stage": "resume"})

    def delivery_stopped(self, jid):
        # Only a positive terminal response can end a local delivery failure.
        task = self.tasks.get(jid)
        if not task or not task.done() or jid in self.recovery:
            return False
        saved = self.receipts.read(jid + ".json")
        return bool(saved and saved.get("completed") is True)

    async def can_detach(self, jid):
        task = self.tasks.get(jid)
        if jid in self.recovery or (task is None and jid not in self.restored):
            return False
        if task is not None and not task.done():
            return False
        saved = self.receipts.read(jid + ".json")
        if not saved or set(saved) != {"submitted"} or saved["submitted"] is not True:
            return False
        state = await super().inspect(jid)
        return (
            state.status == "unknown"
            and not state.outputs
            and not (self.root / jid / "000.mp4").exists()
        )

    async def close_verified_wait(self, execution_id, outcome):
        state = await super().inspect(execution_id)
        name = execution_id + ".json"
        saved = self.receipts.read(name)
        if (
            state.status != "unknown"
            or not saved
            or saved.get("submitted") is not True
            or saved.get("id")
            or saved.get("local_wait_closed")
            or execution_id in self.recovery
        ):
            raise ValueError("Cannot close an active or recoverable interaction")
        self.receipts.write(
            name, {**saved, "local_wait_closed": True, "confirmed_outcome": outcome}
        )
        self.restored.pop(execution_id, None)
        return JobSnapshot("cancelled", {"code": "omni_local_wait_closed"})

    async def cancel(self, execution_id):
        # A legacy reservation survives a restart, but its synchronous worker cannot.
        # Only an explicit cancel can close this local wait. Never assert remote cancellation.
        state = await super().inspect(execution_id)
        if state.status != "unknown":
            return state
        saved = self.receipts.read(execution_id + ".json")
        if (saved is None and execution_id in self.restored) or (saved and saved.get("completed")):
            if saved is None:
                saved = {}
            self.receipts.write(execution_id + ".json", {**saved, "local_wait_closed": True})
            self.restored.pop(execution_id, None)
            self.recovery.pop(execution_id, None)
            return JobSnapshot("cancelled", {"code": "omni_local_wait_closed"})
        if saved and saved.get("local_wait_closed"):
            return JobSnapshot("cancelled", {"code": "omni_local_wait_closed"})
        return state

    async def generate(self, job_id, parts, p):
        return await self._run(job_id, p, self.body(parts, p), None)

    async def _run(self, job_id, p, body, interaction):
        headers = {
            "x-goog-api-key": self.key.get_secret_value(),
            "Api-Revision": "2026-05-20",
            "Accept-Encoding": "identity",
        }
        name = job_id + ".json"
        self.stages[job_id] = "submit" if body is not None else "resume"
        try:
            async with (
                asyncio.timeout(1800),
                httpx.AsyncClient(
                    transport=self.transport,
                    trust_env=False,
                    timeout=self.timeout,
                    follow_redirects=False,
                ) as client,
            ):
                if body is not None:
                    self.receipts.write(name, {"submitted": True})
                    async with client.stream(
                        "POST", ENDPOINT, json=body, headers=headers
                    ) as response:
                        if response.status_code in {400, 401, 403, 404, 413, 422, 429}:
                            return JobSnapshot("failed", await _rejection(response))
                        if response.status_code not in (200, 202):
                            return JobSnapshot(
                                "unknown", {"code": f"omni_submit_http_{response.status_code}"}
                            )
                        raw = await _read_file_response(
                            response, self.response_limit, accepted=(200, 202)
                        )
                    self.stages[job_id] = "acknowledgement"
                    doc = json.loads(raw)
                    interaction = doc.get("id")
                    if interaction is not None:
                        self._check_id(interaction)
                        self.receipts.write(name, {"id": interaction})
                else:
                    self._check_id(interaction)
                    doc = {"status": "in_progress"}

                self.stages[job_id] = "generation"
                while doc.get("status") in (
                    "in_progress",
                    "queued",
                    "running",
                    "pending",
                ):
                    self._check_id(interaction)
                    await asyncio.sleep(POLL_DELAY)
                    async with client.stream(
                        "GET", ENDPOINT + "/" + interaction, headers=headers
                    ) as response:
                        raw = await _read_file_response(response, self.response_limit)
                    doc = json.loads(raw)
                    if doc.get("id", interaction) != interaction:
                        raise ValueError("Interaction mismatch")
                if doc.get("status") in ("failed", "cancelled", "canceled"):
                    return JobSnapshot(
                        "failed" if doc["status"] == "failed" else "cancelled",
                        {"code": "omni_generation_" + doc["status"]},
                    )
                if doc.get("status") == "completed":
                    self.receipts.write(name, {"id": interaction, "completed": True})
                self.stages[job_id] = "response"
                video = await asyncio.to_thread(self._video_result, raw)
                if isinstance(video, str):
                    self.stages[job_id] = "download"
                    video = await self._download(client, video)
                self.stages[job_id] = "validation"
                video = await self._validated(video, p)
                self.stages[job_id] = "save"
                with AssetFiles(self.root, job_id) as files:
                    files.write(self.filename, video, replace=False)
                return self.completed()
        except Exception as exc:
            phase = self.stages[job_id]
            completed = phase in ("response", "validation", "download", "save")
            if completed:
                self.delivery_failures[job_id] = self.delivery_failures.get(job_id, 0) + 1
            if interaction and (
                phase in ("generation", "resume")
                or (
                    phase in ("response", "download", "save") and self.delivery_failures[job_id] < 3
                )
            ):
                self.recovery[job_id] = (p, asyncio.get_running_loop().time() + 30)
            reason = (
                "timeout" if isinstance(exc, (TimeoutError, httpx.TimeoutException)) else "error"
            )
            return JobSnapshot("unknown", {"code": f"omni_{phase}_{reason}"})
        finally:
            self.stages.pop(job_id, None)

    @staticmethod
    def _check_id(value):
        if not isinstance(value, str) or not re.fullmatch(
            r"[A-Za-z0-9_~=-][A-Za-z0-9_.~=-]{0,1023}", value
        ):
            raise ValueError("Invalid interaction identifier")

    @staticmethod
    def monthly_limit(settings):
        return settings.omni_monthly_calls

    @staticmethod
    def input_types(refs, p):
        types = NanoProvider.input_types(refs, p)
        if p.mode in ("motion", "edit", "extend"):
            types[f"reference_{len(refs) - 1}"] = {"video/mp4"}
        return types

    @staticmethod
    def encode_input(raw, mime, p):
        if mime != "video/mp4":
            return NanoProvider.encode_input(raw, mime, p)
        clip = validate_video_input(raw)
        if p.mode == "motion" and clip["frames"] > 3 * clip["fps"]:
            raise ValueError("Motion guide exceeds three seconds")
        return "video", mime, remux(raw, p.mode == "motion" or p.silent)

    @staticmethod
    def body(parts, p):
        directions = {
            "text": "",
            "motion": "Use the video to guide motion and camera for a new shot. ",
            "storyboard": "Animate through the supplied keyframes in order. ",
            "edit": "Edit the attached video. ",
            "extend": "Extend this video seamlessly at the end. ",
            "start": "Use the supplied image as the first frame. ",
            "frames": "Interpolate from the first image to the second as the last frame. ",
            "references": "Use these images as visual references, not fixed keyframes. ",
        }
        prompt = {
            "type": "text",
            "text": directions[p.mode] + ("Generate silent video. " if p.silent else "") + p.prompt,
        }
        return {
            "model": MODEL,
            # Hosted URI delivery requires interaction storage.
            "store": True,
            "background": True,
            "input": [*parts[1:], prompt],
            "response_format": {
                "type": "video",
                "delivery": "uri",
                "duration": f"{p.duration}s",
                "resolution": p.resolution,
                "aspect_ratio": p.aspect_ratio,
            },
        }

    @staticmethod
    def _video_result(raw):
        response = json.loads(raw)
        if response.get("status") != "completed":
            raise ValueError("No completed video")
        videos = [
            item
            for step in response.get("steps", [])
            if step["type"] == "model_output"
            for item in step["content"]
            if item["type"] == "video"
        ]
        if not videos and isinstance(response.get("output_video"), dict):
            videos = [response["output_video"]]
        if len(videos) != 1 or videos[0].get("mime_type", "video/mp4") != "video/mp4":
            raise ValueError("Expected one MP4")
        video = videos[0]
        if bool(video.get("data")) == bool(video.get("uri")):
            raise ValueError("Expected a single video source")
        if video.get("data"):
            return base64.b64decode(video["data"], validate=True)
        # Only the file ID is reusable. Never send a credential to a model-provided URL.
        match = FILE_URI.fullmatch(video["uri"])
        if not match:
            raise ValueError("Unexpected Gemini file reference")
        return match[1]

    async def _download(self, client, file_id):
        url = FILE_API + file_id
        headers = {
            "x-goog-api-key": self.key.get_secret_value(),
            "Accept-Encoding": "identity",
        }
        for attempt in range(POLL_ATTEMPTS):
            if attempt:
                await asyncio.sleep(POLL_DELAY)
            async with client.stream("GET", url, headers=headers) as response:
                metadata = json.loads(await _read_file_response(response, 64 * 1024))
            if (
                metadata.get("name", "files/" + file_id) != "files/" + file_id
                or metadata.get("mimeType", "video/mp4") != "video/mp4"
                or int(metadata.get("sizeBytes", 0)) > MP4_LIMIT
            ):
                raise ValueError("Unexpected Gemini video metadata")
            if metadata.get("state") == "ACTIVE":
                break
            if metadata.get("state") != "PROCESSING":
                raise ValueError("Gemini video unavailable")
        else:
            raise ValueError("Gemini video not ready")

        async with client.stream("GET", url + ":download?alt=media", headers=headers) as response:
            if response.status_code not in (301, 302, 303, 307, 308):
                return await _read_file_response(response, MP4_LIMIT)
            location = response.headers["location"]
        # One HTTPS handoff only. Use a fresh unsigned request, without client cookies
        # or default headers. Avoid logging signed download URLs via HTTPX's client.
        if (
            not location.startswith("https://storage.googleapis.com/")
            or self.key.get_secret_value() in location
            or "#" in location
        ):
            raise ValueError("Unexpected Gemini file redirect")
        request = httpx.Request("GET", location, headers={"Accept-Encoding": "identity"})
        transport = (
            contextlib.nullcontext(self.transport)
            if self.transport is not None
            else httpx.AsyncHTTPTransport(trust_env=False)
        )
        async with transport as remote:
            response = await remote.handle_async_request(request)
            try:
                return await _read_file_response(response, MP4_LIMIT)
            finally:
                await response.aclose()

    async def decode_result(self, client, raw, p):
        video = await asyncio.to_thread(self._video_result, raw)
        if isinstance(video, str):
            video = await self._download(client, video)
        return await self._validated(video, p)

    @staticmethod
    async def _validated(video, p):
        await asyncio.to_thread(validate_mp4, video, p)
        if p.silent:
            video = await asyncio.to_thread(remux, video, True)
            await asyncio.to_thread(validate_mp4, video, p)
            with av.open(io.BytesIO(video), format="mov") as container:
                if container.streams.audio:
                    raise ValueError("Unexpected sound")
        return video

    @staticmethod
    def completed():
        role = OutputRole("video", "video_clip")
        output = ProviderOutput("0", "000.mp4", "video", "video/mp4", role)
        return JobSnapshot("completed", outputs=(output,))
