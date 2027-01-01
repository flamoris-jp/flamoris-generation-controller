"""Opt-in ComfyUI music recipes for composition and generation."""

import hashlib
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator

from .models import model_name
from .yue2_native_descriptor import NativeYuE2SourceRevision, native_yue2_controls
from .yue2_native_graph import NativeYuE2Policy
from .yue2_native_parameters import NativeYuE2Parameters, _Parameters

PROVIDER = "comfyui-music"
TEMPLATES = ("music-compose", "music-native-generate")
SOURCE = "c21722a1c0b596629d055ac5f55490f42859ecdb"
NODES = frozenset(
    {
        "CheckpointLoaderSimple",
        "YuE2GenerateABC",
        "YuE2GenerateMusic",
        "EmptyYuE2LatentAudio",
        "ConditioningZeroOut",
        "KSampler",
        "VAEDecodeAudio",
        "SaveAudio",
        "PreviewAny",
    }
)


class NativeMusicConfig(_Parameters):
    source_revision: NativeYuE2SourceRevision
    checkpoint: str = Field(strict=True, max_length=256)
    checkpoint_sha256: str = Field(pattern=r"^[a-f0-9]{64}$", strict=True)
    node_manifest: str = Field(pattern=r"^sha256:[a-f0-9]{64}$", strict=True)
    max_duration: float = Field(default=120, ge=0.04, le=120, strict=True, allow_inf_nan=False)
    max_steps: int = Field(default=64, ge=1, le=64, strict=True)
    samplers: tuple[str, ...] = ("dpm_2",)
    schedulers: tuple[str, ...] = ("sgm_uniform",)

    _checkpoint = field_validator("checkpoint")(model_name)

    @property
    def policy(self):
        return NativeYuE2Policy(
            max_duration=self.max_duration,
            max_steps=self.max_steps,
            approved_checkpoints={self.checkpoint},
            approved_samplers=frozenset(self.samplers),
            approved_schedulers=frozenset(self.schedulers),
        )

    @property
    def digest(self):
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()

    @classmethod
    def read(cls, path: Path):
        if path.is_symlink() or path.stat().st_size > 16384:
            raise ValueError("Invalid native Music configuration")
        config = cls.model_validate_json(path.read_bytes())
        native_yue2_controls(config.policy)  # Validate every advertised default.
        return config


class NativeMusicRecipe(_Parameters):
    schema_version: Literal[15] = 15
    template: Literal["music-compose", "music-native-generate"]
    profile_digest: str = Field(pattern=r"^[a-f0-9]{64}$", strict=True)
    parameters: NativeYuE2Parameters

    @property
    def operation(self):
        return "music.compose" if self.template == TEMPLATES[0] else "music.native.generate"


def native_music_descriptor(config, template):
    if template not in TEMPLATES:
        raise ValueError("Unknown native Music template")
    compose = template == TEMPLATES[0]
    return {
        "id": template,
        "name": "YuE2 compose ABC" if compose else "YuE2 native music",
        "kind": "native",
        "metadata_schema_version": 2,
        "schema_version": 15,
        "version": 1,
        "provider_id": PROVIDER,
        "capability_id": "music.compose" if compose else "music.native.generate",
        "parameters": NativeYuE2Parameters.model_json_schema(),
        "input_roles": [],
        "output_roles": (
            [{"port": "score", "role": "score", "media_kind": "score"}]
            if compose
            else [
                {"port": "audio", "role": "audio", "media_kind": "audio"},
                {"port": "score", "role": "score", "media_kind": "score", "optional": True},
            ]
        )
        + [{"port": "metadata", "role": "metadata", "media_kind": "metadata"}],
        "qualification": "configured-comfy-contract",
        "readiness": {"status": "not-attested"},
        "native_music": {
            "profile": "yue2-comfy-v1",
            "source_revision": config.source_revision,
            "profile_digest": config.digest,
        },
        "controls": {
            **native_yue2_controls(config.policy),
            "status": "configured-contract",
            "submittable": True,
        },
        "limits": {
            "maxDuration": config.max_duration,
            "maxSteps": config.max_steps,
            "samplers": list(config.samplers),
            "schedulers": list(config.schedulers),
        },
    }
