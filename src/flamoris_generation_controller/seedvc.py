"""Bounded SeedVC v1 parameter and waveform contract."""

import io
import wave
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .reference_audio import validate_reference_audio

UPSTREAM_REVISION = "51383efd921027683c89e5348211d93ff12ac2a8"
MAX_OUTPUT_BYTES = 8 * 1024**2


class SeedVCParameters(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)

    source_audio: str = Field(pattern=r"^[a-f0-9]{32}$")
    reference_audio: str = Field(pattern=r"^[a-f0-9]{32}$")
    mode: Literal["speech", "singing"] = "speech"
    diffusion_steps: int = Field(default=30, ge=1, le=100)
    length_adjust: float = Field(default=1.0, ge=0.75, le=1.25, allow_inf_nan=False)
    inference_cfg_rate: float = Field(default=0.7, ge=0, le=1, allow_inf_nan=False)
    auto_f0_adjust: bool = False
    semi_tone_shift: int = Field(default=0, ge=-12, le=12)

    @model_validator(mode="after")
    def pitch_policy(self):
        if self.mode == "speech" and (self.auto_f0_adjust or self.semi_tone_shift):
            raise ValueError("Pitch adjustment requires the singing/F0 model")
        return self

    @property
    def sample_rate(self):
        return 44100 if self.mode == "singing" else 22050

    def cli_options(self):
        """Only typed scalar arguments; adapters own all paths and model selection."""
        return [
            "--diffusion-steps",
            str(self.diffusion_steps),
            "--length-adjust",
            str(self.length_adjust),
            "--inference-cfg-rate",
            str(self.inference_cfg_rate),
            "--f0-condition",
            str(self.mode == "singing").lower(),
            "--auto-f0-adjust",
            str(self.auto_f0_adjust).lower(),
            "--semi-tone-shift",
            str(self.semi_tone_shift),
        ]


def validate_seedvc_inputs(source, reference):
    """Reuse existing bounded PCM16 inputs; avoid implicit upstream ref truncation."""
    source_meta = validate_reference_audio(source)
    reference_meta = validate_reference_audio(reference)
    if not 0.5 <= source_meta["duration_seconds"] <= 30:
        raise ValueError("SeedVC source must be between 0.5 and 30 seconds")
    if not 1 <= reference_meta["duration_seconds"] <= 25:
        raise ValueError("SeedVC reference must be between 1 and 25 seconds")
    return source_meta, reference_meta


def validate_seedvc_output(data, params: SeedVCParameters, source_seconds):
    """Check waveform shape and expected duration, not vocal similarity or F0 fidelity."""
    if (
        not isinstance(data, bytes)
        or not 0 < len(data) <= MAX_OUTPUT_BYTES
        or type(source_seconds) not in (int, float)
        or not 0.5 <= source_seconds <= 30
    ):
        raise ValueError("Invalid bounded SeedVC output")
    expected = source_seconds * params.length_adjust
    tolerance = max(0.25, expected * 0.05)
    try:
        with wave.open(io.BytesIO(data), "rb") as audio:
            frames = audio.getnframes()
            rate = audio.getframerate()
            if (
                audio.getcomptype() != "NONE"
                or audio.getsampwidth() != 2
                or audio.getnchannels() != 1
                or rate != params.sample_rate
                or not 0 < frames <= rate * 40
                or abs(frames / rate - expected) > tolerance
                or len(audio.readframes(frames + 1)) != frames * 2
            ):
                raise ValueError("SeedVC output waveform does not match its profile")
    except (wave.Error, EOFError) as exc:
        raise ValueError("Invalid SeedVC output WAV") from exc
    return {"sample_rate": rate, "channels": 1, "duration_seconds": frames / rate}


SEEDVC_TEMPLATE = "voice-convert"
SEEDVC_PROVIDER = "comfyui"
SEEDVC_CAPABILITY = "audio.voice.convert"
COMFY_PROFILE = "seedvc-comfy-v1"
NODE_REVISION = "02c0cb8b05121dd9e391b4287c8e28e0eb4e79a4"
REQUIRED_NODES = frozenset({"LoadAudio", "SeedVCRun", "SaveAudio"})


class SeedVCRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)

    schema_version: Literal[12] = 12
    template: Literal["voice-convert"] = SEEDVC_TEMPLATE
    parameters: SeedVCParameters


def seedvc_descriptor():
    parameters = {}
    roles = []
    for name, schema in SeedVCParameters.model_json_schema()["properties"].items():
        spec = {
            key: value
            for key, value in schema.items()
            if key in {"type", "default", "minimum", "maximum", "enum"}
        }
        if name in {"source_audio", "reference_audio"}:
            spec.update(type="managed_input", media_types=["audio/wav"], max_bytes=8 * 1024**2)
            roles.append({"parameter": name, "role": name, "media_kind": "audio"})
        parameters[name] = {**spec, "role": name, "required": "default" not in schema}
    return {
        "id": SEEDVC_TEMPLATE,
        "name": "SeedVC speech / singing conversion",
        "kind": "native",
        "metadata_schema_version": 2,
        "schema_version": 12,
        "version": 1,
        "provider_id": SEEDVC_PROVIDER,
        "capability_id": SEEDVC_CAPABILITY,
        "parameters": parameters,
        "input_roles": roles,
        "output_roles": [{"port": "audio", "role": "audio", "media_kind": "audio"}],
        "qualification": "configured-comfy-contract",
        "voice_conversion": {"profile": COMFY_PROFILE, "node_revision": NODE_REVISION},
        "readiness": {"status": "not-attested"},
    }
