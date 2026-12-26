"""Versioned, transport-neutral request and trusted ingress contracts."""

from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .config import ModelKind
from .provenance import ExternalProvenance

API_PATH = "/api/v1/generation"
MAX_REQUEST_BYTES = 512 * 1024
MAX_RESPONSE_BYTES = 2 * 1024**2
OpaqueID = Annotated[str, Field(min_length=1, max_length=512)]
UUID = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$", max_length=32)]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$", max_length=64)]


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


class TrainedList(Request):
    after: UUID | None = None


class TrainedRegister(Request):
    job_id: UUID
    model_name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,95}\.safetensors$")
    sha256: Digest


class ModelsList(Request):
    kind: ModelKind | None = None


class ModelGet(Request):
    # Retain the domain's 1024-byte filename plus the longest kind prefix.
    model_id: Annotated[str, Field(min_length=1, max_length=1040)]


class CapabilityGet(Request):
    capability_id: OpaqueID


class Build(Request):
    template: Annotated[str, Field(min_length=1, max_length=128)]
    parameters: dict[str, Any]
    definition_version: Annotated[int, Field(ge=1)] | None = None
    definition_digest: Digest | None = None
    require_ready: bool = False


class Recipe(Request):
    workflow_id: OpaqueID


class RegisterComfy(Request):
    name: Annotated[str, Field(min_length=1, max_length=120)]
    graph: dict[str, Any]
    declaration: dict[str, Any] | None = None


class GetComfy(Request):
    definition_id: Annotated[str, Field(pattern=r"^comfy-[a-f0-9]{64}$")]


class Job(Request):
    job_id: OpaqueID


class ExternalJobs(Request):
    actor: ExternalProvenance
    after: Annotated[int, Field(ge=0, le=2**53 - 1)] = 0
    limit: Annotated[int, Field(ge=1, le=16)] = 8


class Asset(Request):
    asset_id: OpaqueID


class AssetRead(Asset):
    sha256: Digest
    offset: Annotated[int, Field(ge=0, le=4 * 1024**3)]
    length: Annotated[int, Field(ge=1, le=256 * 1024)] = 256 * 1024


class Input(Request):
    input_id: OpaqueID


class Upload(Request):
    upload_id: UUID


class UploadBegin(Upload):
    mime_type: Literal["image/png", "image/jpeg", "image/webp", "audio/wav", "video/mp4"]
    size_bytes: Annotated[int, Field(ge=1, le=8 * 1024**2)]
    sha256: Digest


class UploadWrite(Upload):
    offset: Annotated[int, Field(ge=0, lt=8 * 1024**2)]
    data_base64: Annotated[str, Field(min_length=1, max_length=349528)]
    chunk_sha256: Digest


EXTERNAL_ONLY = {"loras.list": TrainedList, "loras.register": TrainedRegister}


OPERATIONS: dict[str, type[Request]] = {
    "system.health": Request,
    "capabilities.list": Request,
    "capabilities.get": CapabilityGet,
    "models.list": ModelsList,
    "models.get": ModelGet,
    "workflows.list": Request,
    "workflows.build": Build,
    "workflows.save": Recipe,
    "comfy.register": RegisterComfy,
    "comfy.get": GetComfy,
    "jobs.submit": Recipe,
    "jobs.status": Job,
    "jobs.result": Job,
    "jobs.cancel": Job,
    "assets.list": Job,
    "assets.delete": Asset,
    "assets.get": Asset,
    "assets.prepare": Asset,
    "assets.read": AssetRead,
    "inputs.create": Asset,
    "inputs.get": Input,
    "inputs.delete": Input,
    "inputs.upload.begin": UploadBegin,
    "inputs.upload.write": UploadWrite,
    "inputs.upload.finish": Upload,
}


class WaitOwner(Request):
    actor: ExternalProvenance


class DetachWait(WaitOwner):
    job_id: UUID
    confirm: Literal["local-only"]


class TrainingStatus(Request):
    owner: str = Field(pattern=r"^[a-f0-9]{8}(-[a-f0-9]{4}){3}-[a-f0-9]{12}$")
    request_id: Digest


class TrainingScore(TrainingStatus):
    index: int = Field(ge=0, le=99)


class TrainingStart(TrainingStatus):
    manifest: dict[str, Any]


INTERNAL_OPERATIONS = {
    "training.start": TrainingStart,
    "training.status": TrainingStatus,
    "training.score": TrainingScore,
    "training.audio": TrainingStatus,
    **OPERATIONS,
    "jobs.external.list": ExternalJobs,
    "jobs.external.wait": WaitOwner,
    "jobs.external.detach": DetachWait,
}


@dataclass(frozen=True)
class CallerContext:
    """Trusted adapter value, never accepted from request JSON or identity headers.

    Service permission is separate from Studio user ownership and provenance.
    Library callers are trusted code in the authority process.
    """

    source: Literal["internal-service", "external-mcp"]
    permissions: frozenset[str]
    provenance: ExternalProvenance | None = None

    @classmethod
    def internal(cls):
        return cls("internal-service", frozenset(INTERNAL_OPERATIONS))

    @classmethod
    def external(cls, provenance: ExternalProvenance | None = None):
        return cls("external-mcp", frozenset(OPERATIONS | EXTERNAL_ONLY), provenance)


@dataclass(frozen=True)
class AssetContent:
    data: bytes
    mime_type: str
    format: str


class ControllerError(RuntimeError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)
