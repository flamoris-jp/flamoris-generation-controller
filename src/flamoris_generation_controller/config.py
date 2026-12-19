"""Environment-only provider/storage configuration owned by Controller."""

import json
import os
import re
from pathlib import Path
from typing import Annotated, ClassVar, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    SecretStr,
    ValidationInfo,
    field_validator,
    model_validator,
)

ModelKind = Literal[
    "checkpoint",
    "lora",
    "vae",
    "controlnet",
    "ipadapter",
    "clip",
    "clip_vision",
    "diffusion_model",
    "text_encoder",
    "unet",
    "upscale_model",
]
MODEL_FOLDERS: dict[str, str] = {
    "checkpoint": "checkpoints",
    "lora": "loras",
    "vae": "vae",
    "controlnet": "controlnet",
    "ipadapter": "ipadapter",
    "clip": "clip",
    "clip_vision": "clip_vision",
    "diffusion_model": "diffusion_models",
    "text_encoder": "text_encoders",
    "unet": "unet",
    "upscale_model": "upscale_models",
}


class UpscaleModelApproval(BaseModel):
    """Operator-reviewed properties; never inferred by loading weights here."""

    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    native_scale: Literal[4]
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


MonthlyCalls = Annotated[int, Field(ge=0, le=10000)] | Literal["unlimited"]


class LegacyWeight(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    bytes: int = Field(gt=0, le=256 * 1024**2)
    pairs: int = Field(gt=0)


class LoraGrant(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    issuer: str = Field(min_length=1, max_length=128)
    subject: str = Field(min_length=1, max_length=128)
    allow_register: bool = False
    recovered: dict[Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")], LegacyWeight] = Field(
        default_factory=dict, max_length=128
    )
    # Only explicitly attributed anonymous receipts, never another signed actor.
    legacy_jobs: list[Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]] = Field(
        default_factory=list, max_length=128
    )


class Settings(BaseModel):
    lora_grants: list[LoraGrant] = Field(default_factory=list, max_length=128)

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    comfyui_url: HttpUrl = HttpUrl("http://localhost:8188")
    model_root: Path = Path("models")
    model_dirs: dict[ModelKind, list[Path]] = Field(default_factory=dict)
    workflow_dir: Path = Path(".generation/workflows")
    output_dir: Path = Path(".generation/outputs")
    comfyui_output_root: Path | None = None
    comfyui_input_root: Path | None = None
    provider_input_max_files: int = Field(default=128, ge=1, le=128)
    provider_input_max_bytes: int = Field(default=512 * 1024**2, ge=1, le=512 * 1024**2)
    provider_cleanup_enabled: bool = False
    provider_retention_days: int = Field(default=30, ge=0, le=36500)
    request_timeout: float = Field(default=30, gt=0, le=300, allow_inf_nan=False)
    transfer_max_bytes: int = Field(default=1024**3, ge=1, le=4 * 1024**3)
    transfer_disk_bytes: int = Field(default=8 * 1024**3, ge=1, le=64 * 1024**3)
    targeted_interrupt: bool = False
    declared_comfy_nodes: list[str] = Field(default_factory=list, max_length=256)
    image_upscale_models: dict[str, UpscaleModelApproval] = Field(
        default_factory=dict, max_length=64
    )
    irodori_config: Path | None = None
    irodori_url: HttpUrl | None = None
    irodori_model: str = Field(default="irodori-tts", min_length=1, max_length=128)
    irodori_token: str | None = Field(default=None, min_length=1, max_length=512, repr=False)
    irodori_timeout: float = Field(default=900, ge=5, le=1800, allow_inf_nan=False)
    yue2_comfy_config: Path | None = None
    sheetsage2_config: Path | None = None
    rife_comfy_manifest: str | None = Field(default=None, pattern=r"^sha256:[a-f0-9]{64}$")
    seedvr2_comfy_manifest: str | None = Field(default=None, pattern=r"^sha256:[a-f0-9]{64}$")
    seedvc_comfy_manifest: str | None = Field(default=None, pattern=r"^sha256:[a-f0-9]{64}$")

    nano_key_file: Path | None = None
    nano_api_key: SecretStr | None = Field(default=None, repr=False, exclude=True)
    omni_monthly_calls: MonthlyCalls = 0
    nano_monthly_calls: MonthlyCalls = 0

    env_fields: ClassVar[dict[str, str]] = {
        "NANO_KEY_FILE": "nano_key_file",
        "NANO_API_KEY": "nano_api_key",
        "OMNI_MONTHLY_CALLS": "omni_monthly_calls",
        "NANO_MONTHLY_CALLS": "nano_monthly_calls",
        "COMFYUI_URL": "comfyui_url",
        "MODEL_ROOT": "model_root",
        "WORKFLOW_DIR": "workflow_dir",
        "OUTPUT_DIR": "output_dir",
        "COMFYUI_OUTPUT_ROOT": "comfyui_output_root",
        "COMFYUI_INPUT_ROOT": "comfyui_input_root",
        "PROVIDER_INPUT_MAX_FILES": "provider_input_max_files",
        "PROVIDER_INPUT_MAX_BYTES": "provider_input_max_bytes",
        "PROVIDER_CLEANUP_ENABLED": "provider_cleanup_enabled",
        "PROVIDER_RETENTION_DAYS": "provider_retention_days",
        "REQUEST_TIMEOUT": "request_timeout",
        "TRANSFER_MAX_BYTES": "transfer_max_bytes",
        "TRANSFER_DISK_BYTES": "transfer_disk_bytes",
        "TARGETED_INTERRUPT": "targeted_interrupt",
        "IRODORI_CONFIG": "irodori_config",
        "IRODORI_URL": "irodori_url",
        "IRODORI_MODEL": "irodori_model",
        "IRODORI_TOKEN": "irodori_token",
        "IRODORI_TIMEOUT": "irodori_timeout",
        "YUE2_COMFY_CONFIG": "yue2_comfy_config",
        "SHEETSAGE2_CONFIG": "sheetsage2_config",
        "RIFE_COMFY_MANIFEST": "rife_comfy_manifest",
        "SEEDVR2_COMFY_MANIFEST": "seedvr2_comfy_manifest",
        "SEEDVC_COMFY_MANIFEST": "seedvc_comfy_manifest",
    }

    @field_validator("nano_key_file", mode="before")
    @classmethod
    def optional_gemini_file(cls, value):
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("nano_api_key")
    @classmethod
    def gemini_key_source(cls, value, info: ValidationInfo):
        key = value.get_secret_value().strip() if value is not None else ""
        if not key:
            return None
        if info.data.get("nano_key_file") is not None:
            raise ValueError("Configure only one Gemini credential source")
        if not re.fullmatch(r"[a-zA-Z0-9._-]{16,1024}", key):
            raise ValueError("Invalid Gemini credential")
        return SecretStr(key)

    @field_validator("image_upscale_models")
    @classmethod
    def upscale_approval_ids(cls, value):
        from .models import model_name

        for identity in value:
            kind, separator, name = identity.partition(":")
            if not separator or kind != "upscale_model":
                raise ValueError("Upscale approval must reference an upscale_model catalog ID")
            model_name(name)
        return value

    @field_validator("irodori_url")
    @classmethod
    def irodori_origin(cls, value):
        if value is not None and (
            value.username is not None
            or value.password is not None
            or value.query is not None
            or value.fragment is not None
            or value.path not in (None, "/")
        ):
            raise ValueError("Irodori URL must be an operator-configured HTTP origin")
        return value

    @field_validator("irodori_url", "irodori_token", mode="before")
    @classmethod
    def optional_irodori_value(cls, value):
        return None if value == "" else value

    @field_validator("irodori_model", "irodori_token")
    @classmethod
    def irodori_printable(cls, value):
        if value is not None and (
            not value.isascii() or not value.isprintable() or value != value.strip()
        ):
            raise ValueError("Invalid Irodori configuration")
        return value

    @model_validator(mode="after")
    def irodori_transport(self):
        if self.irodori_config is not None and self.irodori_url is not None:
            raise ValueError("Select exactly one Irodori transport")
        return self

    @staticmethod
    def _masked_credentials(values):
        if isinstance(values, dict) and isinstance(values.get("nano_api_key"), str):
            return {**values, "nano_api_key": SecretStr(values["nano_api_key"])}
        return values

    @model_validator(mode="wrap")
    @classmethod
    def protect_gemini_key(cls, values, handler):
        # Mask the input even in structured errors from other configuration validators.
        return handler(cls._masked_credentials(values))

    @classmethod
    def from_env(cls, **overrides) -> "Settings":

        values = {
            field: os.environ["FLAMORIS_" + suffix]
            for suffix, field in cls.env_fields.items()
            if "FLAMORIS_" + suffix in os.environ
        }
        if "FLAMORIS_DECLARED_COMFY_NODES" in os.environ:
            values["declared_comfy_nodes"] = json.loads(os.environ["FLAMORIS_DECLARED_COMFY_NODES"])
        if "FLAMORIS_LORA_GRANTS" in os.environ:
            values["lora_grants"] = json.loads(os.environ["FLAMORIS_LORA_GRANTS"] or "[]")
        if "FLAMORIS_MODEL_DIRS" in os.environ:
            values["model_dirs"] = json.loads(os.environ["FLAMORIS_MODEL_DIRS"])
        if "FLAMORIS_IMAGE_UPSCALE_MODELS" in os.environ:
            values["image_upscale_models"] = json.loads(
                os.environ["FLAMORIS_IMAGE_UPSCALE_MODELS"] or "{}"
            )
        values.update({key: value for key, value in overrides.items() if value is not None})
        # Subclasses may also run transport-specific checks after core validation.
        return cls.model_validate(cls._masked_credentials(values))

    def roots(self, kind: ModelKind) -> list[Path]:
        return self.model_dirs.get(kind, [self.model_root / MODEL_FOLDERS[kind]])
