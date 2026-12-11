"""Opt-in fixed HTTP contract for a separately managed SeedVC v1 service."""

import asyncio
import hashlib
import json
import os
import re
import stat
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from ..asset_files import AssetFiles
from ..durable import Records
from ..reference_audio import MAX_REFERENCE_BYTES
from ..seedvc import (
    HTTP_PROFILE,
    MAX_OUTPUT_BYTES,
    SEEDVC_CAPABILITY,
    UPSTREAM_REVISION,
    SeedVCRecipe,
    validate_seedvc_inputs,
    validate_seedvc_output,
)
from .base import (
    GenerationRequest,
    JobSnapshot,
    OutputRole,
    ProviderError,
    ProviderHealth,
    ProviderJob,
    ProviderOutput,
    SubmissionRejected,
    SubmissionUnknown,
)

MAX_RECORDS = 128
TERMINAL = {"completed", "failed", "cancelled"}


class SeedVCConfig(BaseModel):
    """Trusted operator configuration; never part of a caller recipe."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)
    url: str = Field(max_length=2048)
    token: SecretStr = Field(min_length=32, max_length=512)
    source_revision: str
    speech_model_revision: str = Field(pattern=r"^sha256:[a-f0-9]{64}$")
    singing_model_revision: str = Field(pattern=r"^sha256:[a-f0-9]{64}$")
    timeout_seconds: float = Field(default=30, ge=1, le=300, allow_inf_nan=False)
    execution_timeout_seconds: int = Field(default=900, ge=5, le=1800)

    @field_validator("url")
    @classmethod
    def origin(cls, value):
        parsed = urlsplit(value)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
            or parsed.path not in {"", "/"}
            or "\\" in value
            or any(ord(c) <= 32 or ord(c) == 127 for c in value)
        ):
            raise ValueError("Invalid SeedVC service origin")
        return value.rstrip("/")

    @field_validator("source_revision")
    @classmethod
    def revision(cls, value):
        if value != UPSTREAM_REVISION:
            raise ValueError("Unsupported SeedVC upstream revision")
        return value

    @field_validator("token")
    @classmethod
    def token_valid(cls, value):
        secret = value.get_secret_value()
        if not secret.isascii() or not secret.isprintable() or secret != secret.strip():
            raise ValueError("Invalid SeedVC service credential")
        return value

    @classmethod
    def read(cls, path):
        fd = os.open(Path(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= 16384:
                raise ValueError("Invalid SeedVC configuration file")
            raw = os.read(fd, 16385)
            if len(raw) != info.st_size:
                raise ValueError("SeedVC configuration changed")
            return cls.model_validate_json(raw)
        finally:
            os.close(fd)

    def model(self, mode):
        return self.singing_model_revision if mode == "singing" else self.speech_model_revision


def _json(data):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate SeedVC response field")
            result[key] = value
        return result

    return json.loads(data, object_pairs_hook=pairs)


def _id(value):
    if type(value) is not str or not re.fullmatch(r"[a-f0-9]{32}", value):
        raise ValueError("Invalid SeedVC execution ID")
    return value


class SeedVCHTTPProvider:
    """A scoped client, not a GPU owner. The service owns execution deadlines."""

    provider_id = "seedvc"

    def __init__(self, config, stage_root, *, transport=None, managed_inputs=None):
        self.config = config
        self.stage_root = stage_root.absolute()
        self.managed_inputs = managed_inputs
        self.client = httpx.AsyncClient(
            transport=transport,
            trust_env=False,
            follow_redirects=False,
            timeout=config.timeout_seconds,
            headers={
                "Accept-Encoding": "identity",
                "Authorization": "Bearer " + config.token.get_secret_value(),
            },
        )
        self._closed = False

    async def _request(self, method, route, *, limit=16384, **kwargs):
        async with asyncio.timeout(self.config.timeout_seconds):
            async with self.client.stream(method, self.config.url + route, **kwargs) as response:
                if response.headers.get("content-encoding", "identity").lower() != "identity":
                    raise ValueError("Encoded SeedVC response is unsupported")
                length = response.headers.get("content-length")
                if length is not None and (
                    not length.isdigit() or len(length) > 10 or int(length) > limit
                ):
                    raise ValueError("SeedVC response exceeds byte limit")
                content = bytearray()
                async for chunk in response.aiter_bytes(chunk_size=65536):
                    if len(content) + len(chunk) > limit:
                        raise ValueError("SeedVC response exceeds byte limit")
                    content.extend(chunk)
                return (
                    response.status_code,
                    response.headers.get("content-type", "").split(";", 1)[0],
                    bytes(content),
                )

    async def health(self):
        available = False
        if not self._closed and self.managed_inputs is not None:
            try:
                status, mime, body = await self._request("GET", "/health")
                available = (
                    status == 200
                    and mime == "application/json"
                    and _json(body)
                    == {
                        "status": "ready",
                        "profile": HTTP_PROFILE,
                        "source_revision": UPSTREAM_REVISION,
                        "speech_model_revision": self.config.speech_model_revision,
                        "singing_model_revision": self.config.singing_model_revision,
                    }
                )
            except Exception:
                pass
        return ProviderHealth(
            available, {"qualification": "configured-http-contract", "runtime_verified": False}
        )

    def _records(self, execution_id):
        return Records(self.stage_root, _id(execution_id), limit=16384)

    def _load(self, execution_id):
        raw = self._records(execution_id).read("request.json")
        if raw is None or raw.get("execution_id") != execution_id:
            raise ValueError("SeedVC execution is not owned")
        recipe = SeedVCRecipe.model_validate(raw["recipe"])
        model = self.config.model(recipe.parameters.mode)
        seconds = raw["source_seconds"]
        if (
            raw["model_revision"] != model
            or type(seconds) not in (int, float)
            or not 0.5 <= seconds <= 30
        ):
            raise ValueError("SeedVC execution identity changed")
        return raw, recipe

    async def submit(self, request: GenerationRequest, job_id):
        if (
            request.operation != SEEDVC_CAPABILITY
            or not isinstance(request.payload, SeedVCRecipe)
            or not (await self.health()).available
        ):
            raise SubmissionRejected("SeedVC provider is unavailable or recipe is invalid")
        recipe = request.payload
        p = recipe.parameters
        try:
            _id(job_id)
            if self.stage_root.exists():
                with os.scandir(self.stage_root) as entries:
                    if (
                        sum(1 for _ in zip(range(MAX_RECORDS), entries, strict=False))
                        >= MAX_RECORDS
                    ):
                        raise ValueError("SeedVC staging capacity exhausted")
            records = self._records(job_id)
            if records.read("request.json") is not None:
                raise ValueError("SeedVC execution already recorded")
            roles = {"source_audio": p.source_audio, "reference_audio": p.reference_audio}
            payloads, metadata = {}, {}
            async with self.managed_inputs.stage(
                job_id, roles, {role: {"audio/wav"} for role in roles}
            ) as readers:
                for role, reader in readers.items():
                    content = bytearray()
                    async for chunk in reader.chunks():
                        if len(content) + len(chunk) > MAX_REFERENCE_BYTES:
                            raise ValueError("SeedVC input exceeds byte limit")
                        content.extend(chunk)
                    payloads[role] = bytes(content)
                    metadata[role] = dict(reader.metadata)
            source_meta, _ = validate_seedvc_inputs(
                payloads["source_audio"], payloads["reference_audio"]
            )
            model = self.config.model(p.mode)
            record = {
                "execution_id": job_id,
                "recipe": recipe.model_dump(mode="json"),
                "source_seconds": source_meta["duration_seconds"],
                "model_revision": model,
            }
            records.write("request.json", record)
        except (OSError, ValueError) as exc:
            raise SubmissionRejected("SeedVC input or staging validation failed") from exc
        fields = {
            "execution_id": job_id,
            "profile": HTTP_PROFILE,
            "model_revision": model,
            "timeout_seconds": self.config.execution_timeout_seconds,
            "parameters": p.model_dump(exclude={"source_audio", "reference_audio"}),
            "input_sha256": {role: meta["sha256"] for role, meta in metadata.items()},
        }
        try:
            status, mime, raw = await self._request(
                "POST",
                "/v1/conversions",
                data={"request": json.dumps(fields, allow_nan=False)},
                files={
                    role: (role + ".wav", payload, "audio/wav")
                    for role, payload in payloads.items()
                },
            )
            # Only this exact authenticated no-acceptance receipt is definitive.
            if (
                status == 422
                and mime == "application/json"
                and _json(raw) == {"execution_id": job_id, "accepted": False}
            ):
                raise SubmissionRejected("SeedVC service rejected the conversion")
            if (
                status != 202
                or mime != "application/json"
                or _json(raw) != {"execution_id": job_id, "accepted": True}
            ):
                raise ValueError("Invalid SeedVC acknowledgement")
        except SubmissionRejected:
            raise
        except asyncio.CancelledError:
            raise
        except Exception:
            raise SubmissionUnknown("SeedVC submission outcome unknown") from None
        return ProviderJob(job_id, metadata)

    def _saved(self, execution_id, record, recipe):
        terminal = self._records(execution_id).read("terminal.json")
        if terminal is None:
            return None
        state = terminal.get("status")
        if state in {"failed", "cancelled"}:
            return JobSnapshot(status=state)
        if state != "completed":
            raise ValueError("Invalid SeedVC terminal record")
        with AssetFiles(self.stage_root, execution_id, create=False) as files:
            data = files.read("audio.wav", MAX_OUTPUT_BYTES)
        if data is None or hashlib.sha256(data).hexdigest() != terminal.get("sha256"):
            raise ValueError("SeedVC output identity changed")
        meta = validate_seedvc_output(data, recipe.parameters, record["source_seconds"])
        return JobSnapshot(
            status="completed",
            outputs=(
                ProviderOutput(
                    "audio", "audio.wav", "audio", "audio/wav", OutputRole("audio", "audio")
                ),
            ),
            metadata={"audio": meta, "voice_conversion": {"profile": HTTP_PROFILE}},
        )

    async def _observe(self, execution_id, *, cancel=False):
        try:
            record, recipe = self._load(execution_id)
            saved = self._saved(execution_id, record, recipe)
            if saved is not None:
                return saved
            route = "/v1/conversions/" + execution_id
            status, mime, raw = await self._request(
                "POST" if cancel else "GET", route + ("/cancel" if cancel else "")
            )
            data = _json(raw)
            if (
                status != 200
                or mime != "application/json"
                or type(data) is not dict
                or data.get("execution_id") != execution_id
                or data.get("model_revision") != record["model_revision"]
            ):
                raise ValueError("Unconfirmed SeedVC execution")
            state = data.get("status")
            if state in {"queued", "running", "cancel_requested"}:
                return JobSnapshot(status=state)
            if state in {"failed", "cancelled"}:
                self._records(execution_id).write("terminal.json", {"status": state})
                return JobSnapshot(status=state)
            if state != "completed":
                raise ValueError("Unknown SeedVC execution state")
            status, mime, wav = await self._request(
                "GET", route + "/result", limit=MAX_OUTPUT_BYTES
            )
            if status != 200 or mime != "audio/wav":
                raise ValueError("SeedVC result unavailable")
            validate_seedvc_output(wav, recipe.parameters, record["source_seconds"])
            with AssetFiles(self.stage_root, execution_id, create=False) as files:
                files.write("audio.wav", wav)
            self._records(execution_id).write(
                "terminal.json", {"status": "completed", "sha256": hashlib.sha256(wav).hexdigest()}
            )
            return self._saved(execution_id, record, recipe)
        except asyncio.CancelledError:
            raise
        except Exception:
            return JobSnapshot(status="unknown", error={"code": "seedvc_execution_unconfirmed"})

    async def inspect(self, execution_id):
        return await self._observe(execution_id)

    async def cancel(self, execution_id):
        return await self._observe(execution_id, cancel=True)

    async def materialize(self, execution_id, output_id):
        try:
            if output_id != "audio":
                raise ValueError("Invalid SeedVC output")
            record, recipe = self._load(execution_id)
            snapshot = self._saved(execution_id, record, recipe)
            if snapshot is None or snapshot.status != "completed":
                raise ValueError("SeedVC output unavailable")
            with AssetFiles(self.stage_root, execution_id, create=False) as files:
                wav = files.read("audio.wav", MAX_OUTPUT_BYTES)
            terminal = self._records(execution_id).read("terminal.json")
            if wav is None or hashlib.sha256(wav).hexdigest() != terminal["sha256"]:
                raise ValueError("SeedVC output changed")
            return wav
        except (ValueError, OSError, KeyError) as exc:
            raise ProviderError("SeedVC output unavailable") from exc

    async def stream_output(self, execution_id, output_id):
        from ..transfers import CHUNK_BYTES

        data = await self.materialize(execution_id, output_id)
        for offset in range(0, len(data), CHUNK_BYTES):
            yield data[offset : offset + CHUNK_BYTES]
            await asyncio.sleep(0)

    async def close(self):
        # The separately managed service retains its own job and deadline. A
        # controller restart is observation, never a second POST or global stop.
        self._closed = True
        await self.client.aclose()
