"""Pure parameter contract for the proposed native ComfyUI YuE2 profile.

Not a registered recipe or execution authority. Installed graph/node/model
qualification and operator limits must be applied before exposing this profile.
"""

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .music_score import validate_abc_text

MAX_SEED = 2**53 - 1  # Exact browser/JSON integer range.


class _Parameters(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, hide_input_in_errors=True, validate_default=True
    )


class CompositionParameters(_Parameters):
    seed: int = Field(default=0, ge=0, le=MAX_SEED, strict=True)
    max_abc_tokens: int = Field(default=8192, ge=1, le=20000, strict=True)
    temperature: float = Field(default=0.7, ge=0, le=5, strict=True, allow_inf_nan=False)
    top_p: float = Field(default=0.9, ge=0.01, le=1, strict=True, allow_inf_nan=False)
    top_k: int = Field(default=30, ge=1, le=32768, strict=True)
    repetition_penalty: float = Field(
        default=1.005, ge=0.01, le=10, strict=True, allow_inf_nan=False
    )
    penalty_window: int = Field(default=100, ge=1, le=20000, strict=True)


class SemanticParameters(_Parameters):
    seed: int = Field(default=0, ge=0, le=MAX_SEED, strict=True)
    max_duration: float = Field(default=30, ge=0.04, le=900, strict=True, allow_inf_nan=False)
    temperature: float = Field(default=1.0, ge=0, le=5, strict=True, allow_inf_nan=False)
    top_p: float = Field(default=0.95, ge=0.01, le=1, strict=True, allow_inf_nan=False)
    top_k: int = Field(default=100, ge=1, le=32768, strict=True)
    repetition_penalty: float = Field(default=1.2, ge=0.01, le=10, strict=True, allow_inf_nan=False)
    cfg_scale: float | None = Field(default=None, ge=0, le=100, strict=True, allow_inf_nan=False)


class AcousticParameters(_Parameters):
    seed: int = Field(default=0, ge=0, le=MAX_SEED, strict=True)
    steps: int = Field(default=32, ge=1, le=10000, strict=True)
    cfg: float = Field(default=1.0, ge=0, le=100, strict=True, allow_inf_nan=False)
    sampler_name: str = Field(default="dpm_2", min_length=1, max_length=80, strict=True)
    scheduler: str = Field(default="sgm_uniform", min_length=1, max_length=80, strict=True)
    denoise: float = Field(default=1.0, ge=0, le=1, strict=True, allow_inf_nan=False)


class NativeYuE2Parameters(_Parameters):
    style: str = Field(min_length=1, max_length=1024, strict=True)
    lyrics: str = Field(default="", max_length=4096, strict=True)
    score_source: Literal["generate", "provided", "off"] = "generate"
    mode: Literal["full", "melody"] = "full"
    abc: str = Field(default="", max_length=32768, strict=True)
    composition: CompositionParameters = Field(default_factory=CompositionParameters)
    semantic: SemanticParameters = Field(default_factory=SemanticParameters)
    acoustic: AcousticParameters = Field(default_factory=AcousticParameters)

    @field_validator("style", "lyrics", "abc")
    @classmethod
    def bounded_text(cls, value, info):
        limit = {"style": 4096, "lyrics": 16384, "abc": 131072}[info.field_name]
        if any(ord(c) < 32 and c not in "\n\t" for c in value):
            raise ValueError("Unsupported control character in music text")
        try:
            size = len(value.encode("utf-8"))
        except UnicodeEncodeError:
            raise ValueError("Invalid Unicode music text") from None
        if size > limit or (info.field_name == "style" and not value.strip()):
            raise ValueError("Empty style or music text exceeds byte limit")
        return value

    @model_validator(mode="after")
    def score_consistency(self):
        if self.score_source == "provided":
            validate_abc_text(self.abc)
        elif self.abc:
            raise ValueError("ABC is only accepted for a provided score")
        return self

    def node_parameters(
        self,
        *,
        max_duration: float,
        max_steps: int,
        approved_samplers: frozenset[str],
        approved_schedulers: frozenset[str],
    ) -> dict:
        """Map values only; the trusted graph owns node IDs, links and outputs.

        The caller must supply qualified operator limits/catalogs, not client values.
        Reject rather than silently truncate. Generated ABC is a fixed graph link.
        """
        if (
            type(max_duration) not in {int, float}
            or not math.isfinite(max_duration)
            or not 0.04 <= max_duration <= 900
            or type(max_steps) is not int
            or not 1 <= max_steps <= 10000
        ):
            raise ValueError("Invalid operator music limits")
        if self.semantic.max_duration > max_duration or self.acoustic.steps > max_steps:
            raise ValueError("Music request exceeds operator limits")
        if (
            self.acoustic.sampler_name not in approved_samplers
            or self.acoustic.scheduler not in approved_schedulers
        ):
            raise ValueError("Music sampler or scheduler is not approved")
        common = {"style": self.style, "lyrics": self.lyrics, "mode": self.mode}
        semantic = {**common, **self.semantic.model_dump()}
        if self.semantic.cfg_scale is None:
            semantic["cfg_scale"] = 1.01 if self.score_source == "off" else 1.0
        if self.score_source != "generate":
            semantic["abc"] = self.abc
        result = {"semantic": semantic, "acoustic": self.acoustic.model_dump()}
        if self.score_source == "generate":
            result["composition"] = {**common, **self.composition.model_dump()}
        return result
