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

from .nano import NanoProvider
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
    resolution: Literal["360p", "720p", "1080p"] = "720p"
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


async def _read_file_response(response, limit):
    if (
        response.status_code != 200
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
            for step in response["steps"]
            if step["type"] == "model_output"
            for item in step["content"]
            if item["type"] == "video"
        ]
        if len(videos) != 1 or videos[0]["mime_type"] != "video/mp4":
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
