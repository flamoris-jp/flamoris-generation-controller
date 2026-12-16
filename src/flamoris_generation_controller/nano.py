"""Opt-in paid image generation through the Gemini Interactions API."""

import asyncio
import base64
import hashlib
import io
import json
import re
from datetime import UTC, datetime
from typing import Annotated, Literal

import httpx
from PIL import Image
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_serializer,
    model_validator,
)

from .asset_files import AssetFiles
from .providers.base import (
    JobSnapshot,
    ProviderError,
    ProviderHealth,
    ProviderJob,
    ProviderOutput,
    SubmissionRejected,
)

MODEL = "gemini-nano-banana-3"
TEMPLATE = "nano-banana-3"
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/interactions"
PRICES = {"1K": 33600, "2K": 50400, "4K": 113400}
MIMES = {"image/png", "image/jpeg", "image/webp"}
LIMIT = 48 * 1024**2


class NanoParameters(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    prompt: str = Field(min_length=1, max_length=4000, pattern=r"\S")
    aspect_ratio: Literal["1:1", "16:9", "9:16", "4:3", "3:4"] = "1:1"
    image_size: Literal["1K", "2K", "4K"] = "1K"
    transparent: bool = False
    references: list[Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]] = Field(
        default_factory=list, max_length=4
    )
    accept_google_charge: bool = Field(strict=True)

    mask_edit: bool = False
    layers: bool = False

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        result = handler(self)
        if not self.layers:
            result.pop("layers", None)
        if not self.mask_edit:
            result.pop("mask_edit", None)
        return result

    @model_validator(mode="after")
    def validate_mask(self):
        if self.layers and (self.transparent or self.mask_edit or len(self.references) != 1):
            raise ValueError("Provide one unmasked base for layer decomposition")
        if self.mask_edit and len(self.references) != 2:
            raise ValueError("Mask editing requires the base and its mask")
        return self

    @field_validator("accept_google_charge")
    @classmethod
    def confirmed(cls, value):
        if not value:
            raise ValueError("Confirm external paid processing")
        return value


class NanoRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    schema_version: Literal[16] = 16
    template: Literal["nano-banana-3"] = TEMPLATE
    parameters: NanoParameters


def descriptor():
    return {
        "id": TEMPLATE,
        "provider_id": "gemini",
        "capability_id": "image.generate",
        "schema_version": 16,
        "model": MODEL,
        "external_paid": True,
        "output_micro_usd": PRICES.copy(),
        "parameters": NanoParameters.model_json_schema(),
    }


def clean_image(raw, mime, *, output=False, transparent=False):
    with Image.open(io.BytesIO(raw), formats=["PNG", "JPEG", "WEBP"]) as image:
        if (
            Image.MIME[image.format] != mime
            or image.width * image.height > 20_000_000
            or max(image.size) > 8192
            or getattr(image, "is_animated", False)
            or (transparent and "A" not in image.getbands())
        ):
            raise ValueError("Invalid image")
        image.load()
        # Send pixels only. Strip EXIF, comments and any appended payload.
        alpha = "A" in image.getbands() or "transparency" in image.info
        pixels = image.convert("RGBA" if alpha else "RGB")
        pixels.info.clear()
        buf = io.BytesIO()
        pixels.save(buf, "PNG")
        if buf.tell() > (64 if output else 12) * 1024**2:
            raise ValueError("Image exceeds limit")
        return buf.getvalue()


def decode_response(raw, transparent, layers=False):
    response = json.loads(raw)
    if response.get("status") != "completed":
        raise ValueError("No completed result")
    images = [
        item
        for step in response["steps"]
        if step["type"] == "model_output"
        for item in step["content"]
        if item["type"] == "image"
    ]
    if layers:
        if not 3 <= len(images) <= 6:
            raise ValueError("Expected 3 to 6 registered layers")
        result = []
        total = 0
        shape = None
        for i, item in enumerate(images):
            if item["mime_type"] != "image/png":
                raise ValueError("Expected PNG layer")
            data = clean_image(
                base64.b64decode(item["data"], validate=True),
                "image/png",
                output=True,
                transparent=i > 0,
            )
            with Image.open(io.BytesIO(data)) as layer:
                if shape and shape != layer.size:
                    raise ValueError("Unregistered layers")
                shape = layer.size
            total += len(data)
            if total > 64 * 1024**2:
                raise ValueError("Too many layer bytes")
            result.append(data)
        return result
    allowed = {"image/png"} if transparent else {"image/jpeg", "image/png"}
    if len(images) != 1 or images[0]["mime_type"] not in allowed:
        raise ValueError("Expected one supported image")
    return clean_image(
        base64.b64decode(images[0]["data"], validate=True),
        images[0]["mime_type"],
        output=True,
        transparent=transparent,
    )


class NanoProvider:
    provider_id = "gemini"
    model = MODEL
    operation = "image.generate"
    recipe = NanoRecipe
    usage = "nano-usage"
    filename = "000.png"
    timeout = 180
    response_limit = LIMIT

    @staticmethod
    def monthly_limit(settings):
        return settings.nano_monthly_calls

    def __init__(self, settings, transport=None):
        self.root = settings.output_dir
        self.limit = self.monthly_limit(settings)
        if (settings.nano_key_file is None) == (settings.nano_api_key is None) or not self.limit:
            raise ValueError("Configure one Gemini credential and an enabled Google route")
        if settings.nano_key_file is not None:
            with settings.nano_key_file.open("rb") as key_file:
                key = key_file.read(1025).strip()
            if not re.fullmatch(rb"[a-zA-Z0-9._-]{16,1024}", key):
                raise ValueError("Invalid Gemini credential")
            self.key = SecretStr(key.decode())
        else:
            self.key = settings.nano_api_key
        self.transport = transport
        self.tasks = {}
        self.managed_inputs = None

    async def health(self):
        return ProviderHealth(True, {"model": self.model, "external_paid": True})

    def reserve(self, job_id):
        # Single Controller owner and single active job. Count attempts before network IO.
        name = datetime.now(UTC).strftime("%Y-%m.json")
        with AssetFiles(self.root, self.usage) as files:
            raw = files.read(name, 2 * 1024**2)
            entries = json.loads(raw) if raw is not None else []
            # Keep duplicate protection without accumulating an unbounded monthly JSON list.
            marker = "sent-" + hashlib.sha256(job_id.encode()).hexdigest()
            if type(entries) is not list or job_id in entries or files.size(marker) is not None:
                raise SubmissionRejected("Invalid Gemini journal or duplicate job")
            if self.limit == "unlimited":
                files.write(marker, b"", replace=False)
                return
            if len(entries) >= self.limit:
                raise SubmissionRejected("Monthly Gemini attempt limit")
            files.write(name, json.dumps([*entries, job_id]).encode())

    @staticmethod
    def input_types(refs, p):
        return dict.fromkeys(refs, MIMES)

    @staticmethod
    def encode_input(raw, mime, p):
        return "image", "image/png", clean_image(raw, mime)

    async def submit(self, request, job_id):
        if request.operation != self.operation or not isinstance(request.payload, self.recipe):
            raise SubmissionRejected("Invalid Gemini recipe")
        p = request.payload.parameters
        parts = [{"type": "text", "text": p.prompt}]
        refs = {f"reference_{i}": key for i, key in enumerate(p.references)}
        metadata = {}
        try:
            if refs:
                total = 0
                async with self.managed_inputs.stage(
                    job_id, refs, self.input_types(refs, p)
                ) as readers:
                    for name, reader in readers.items():
                        meta = reader.metadata
                        limit = 64 if meta["mime_type"] == "video/mp4" else 8
                        if meta["size_bytes"] > limit * 1024**2:
                            raise ValueError("Oversize input")
                        raw = b"".join([chunk async for chunk in reader.chunks()])
                        kind, mime, png = await asyncio.to_thread(
                            self.encode_input, raw, meta["mime_type"], p
                        )
                        total += len(png)
                        if total > 12 * 1024**2:
                            raise ValueError("Oversize request")
                        metadata[name] = dict(meta)
                        parts.append(
                            {
                                "type": kind,
                                "mime_type": mime,
                                "data": base64.b64encode(png).decode(),
                            }
                        )
            if getattr(p, "mask_edit", False):
                with (
                    Image.open(io.BytesIO(base64.b64decode(parts[1]["data"]))) as base,
                    Image.open(io.BytesIO(base64.b64decode(parts[2]["data"]))) as mask,
                ):
                    if base.size != mask.size or mask.convert("L").getextrema() != (
                        0,
                        255,
                    ):
                        raise ValueError(
                            "Mask must match the base and include selected and unselected areas"
                        )
                for block, role in zip(parts[1:], ("base_image", "mask"), strict=True):
                    block["annotations"] = [{"type": "image_metadata", "reference_type": role}]
            self.reserve(job_id)
        except Exception:
            raise SubmissionRejected("Check Gemini references and submission status") from None
        self.tasks[job_id] = asyncio.create_task(self.generate(job_id, parts, p))
        return ProviderJob(job_id, metadata)

    @staticmethod
    def body(parts, p):
        if p.layers:
            return {
                "model": MODEL,
                "store": False,
                "input": [parts[1], parts[0]],
                "generation_config": {"thinking_level": "high"},
                "response_format": {
                    "type": "image",
                    "mime_type": "image/png",
                    "aspect_ratio": p.aspect_ratio,
                    "image_size": p.image_size,
                },
            }
        return {
            "model": MODEL,
            "store": False,
            "input": parts,
            "response_format": {
                "type": "image",
                "mime_type": "image/png" if p.transparent else "image/jpeg",
                "image_size": p.image_size,
                "aspect_ratio": p.aspect_ratio,
                "background": "transparent" if p.transparent else "opaque",
            },
        }

    async def decode_result(self, client, raw, p):
        return await asyncio.to_thread(decode_response, raw, p.transparent, p.layers)

    async def generate(self, job_id, parts, p):
        body = self.body(parts, p)
        timeout = 600 if getattr(p, "layers", False) else self.timeout
        headers = {
            "x-goog-api-key": self.key.get_secret_value(),
            "Api-Revision": "2026-05-20",
            "Accept-Encoding": "identity",
        }
        try:
            async with (
                asyncio.timeout(timeout + 30),
                httpx.AsyncClient(
                    transport=self.transport,
                    trust_env=False,
                    timeout=timeout,
                    follow_redirects=False,
                ) as client,
                client.stream("POST", ENDPOINT, json=body, headers=headers) as result,
            ):
                if result.status_code in {400, 401, 403, 404, 413, 422, 429}:
                    return JobSnapshot("failed", await _rejection(result))
                encoding = result.headers.get("content-encoding", "identity")
                if result.status_code != 200 or encoding != "identity":
                    return JobSnapshot("unknown")
                raw = bytearray()
                async for block in result.aiter_bytes():
                    if len(raw) + len(block) > self.response_limit:
                        return JobSnapshot("unknown")
                    raw.extend(block)
                data = await self.decode_result(client, raw, p)
            with AssetFiles(self.root, job_id) as files:
                if isinstance(data, list):
                    # Publish layer zero last. An incomplete write cannot look complete.
                    files.write("layer-count", str(len(data)).encode(), replace=False)
                    for i in reversed(range(len(data))):
                        files.write(f"{i:03d}.png", data[i], replace=False)
                    return self.layer_snapshot(len(data))
                files.write(self.filename, data, replace=False)
            return self.completed()
        except Exception:
            return JobSnapshot("unknown", {"code": "gemini_outcome_unknown"})

    @staticmethod
    def completed():
        output = ProviderOutput("0", "000.png", "image", "image/png")
        return JobSnapshot("completed", outputs=(output,))

    @staticmethod
    def layer_snapshot(count):
        return JobSnapshot(
            "completed",
            outputs=tuple(
                ProviderOutput(str(i), f"{i:03d}.png", "image", "image/png") for i in range(count)
            ),
        )

    async def inspect(self, execution_id):
        task = self.tasks.get(execution_id)
        if task:
            return task.result() if task.done() else JobSnapshot("running")
        with AssetFiles(self.root, execution_id) as files:
            if self.filename == "000.png" and files.size("layer-count"):
                count = files.read("layer-count", 1)
                if count in (b"3", b"4", b"5", b"6") and all(
                    files.size(f"{i:03d}.png") for i in range(int(count))
                ):
                    return self.layer_snapshot(int(count))
                return JobSnapshot("unknown")
            if files.size(self.filename):
                return self.completed()
        return JobSnapshot("unknown")

    async def cancel(self, execution_id):
        # A dispatched synchronous interaction cannot be recalled.
        return await self.inspect(execution_id)

    async def materialize(self, execution_id, output_id):
        if self.filename == "000.png" and output_id in ("1", "2", "3", "4", "5"):
            with AssetFiles(self.root, execution_id, create=False) as files:
                count = files.read("layer-count", 1)
                if (
                    count in (b"3", b"4", b"5", b"6")
                    and int(output_id) < int(count)
                    and files.size("000.png")
                ):
                    data = files.read(f"{int(output_id):03d}.png", 64 * 1024**2)
                    if data:
                        return data
        if output_id == "0":
            with AssetFiles(self.root, execution_id, create=False) as files:
                data = files.read(self.filename, 64 * 1024**2)
                if data:
                    return data
        raise ProviderError("Gemini output unavailable")

    async def close(self):
        await asyncio.gather(*self.tasks.values(), return_exceptions=True)


async def _rejection(response: httpx.Response) -> dict[str, str]:
    """Expose only known status names. Never relay vendor text or request data."""
    error = {"code": f"gemini_{response.status_code}"}
    if response.headers.get("content-encoding", "identity") != "identity":
        return error
    raw = bytearray()
    try:
        async with asyncio.timeout(3):
            async for block in response.aiter_bytes():
                if len(raw) + len(block) > 16384:
                    return error
                raw.extend(block)
        reason = json.loads(raw)["error"]["status"]
        if reason in (
            "INVALID_ARGUMENT",
            "PERMISSION_DENIED",
            "NOT_FOUND",
            "UNAUTHENTICATED",
            "RESOURCE_EXHAUSTED",
            "FAILED_PRECONDITION",
            "OUT_OF_RANGE",
        ):
            error["reason"] = reason.lower()
    except (KeyError, ValueError, TypeError, RecursionError, TimeoutError, httpx.HTTPError):
        pass
    return error
