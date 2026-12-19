"""Trusted template builders and saved parameter recipes, not a raw node editing API."""

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .lora_training import MAX_SOURCES
from .models import ModelCatalog, model_name
from .nano import NanoRecipe
from .nano import descriptor as nano_descriptor
from .omni import OmniRecipe
from .omni import descriptor as omni_descriptor
from .postprocess_comfy import CAPABILITY as POSTPROCESS_CAPABILITY
from .postprocess_comfy import (
    POST_RECIPES,
    RIFE_TEMPLATE,
    SEED_TEMPLATE,
    RifeRecipe,
    SeedVRRecipe,
)
from .postprocess_comfy import descriptor as postprocess_descriptor
from .seedvc import (
    SEEDVC_CAPABILITY,
    SEEDVC_PROVIDER,
    SEEDVC_TEMPLATE,
    SeedVCRecipe,
    seedvc_descriptor,
)
from .speech import (
    SPEECH_CAPABILITY,
    SPEECH_PROVIDER,
    SPEECH_REFERENCE_TEMPLATE,
    SPEECH_TEMPLATE,
    ReferenceSpeechRecipe,
    SpeechRecipe,
    reference_speech_descriptor,
    speech_descriptor,
    speech_profile,
)
from .transcription import (
    TRANSCRIPTION_CAPABILITY,
    TRANSCRIPTION_PROVIDER,
    TRANSCRIPTION_TEMPLATE,
    TranscriptionRecipe,
    transcription_descriptor,
    transcription_profile,
)
from .yue2_native import PROVIDER as NATIVE_MUSIC_PROVIDER
from .yue2_native import TEMPLATES as NATIVE_MUSIC_TEMPLATES
from .yue2_native import NativeMusicRecipe, native_music_descriptor

Template = Literal["text-to-image", "text-to-image-lora"]
RETIRED_SCHEMAS = (2, 3, 5)
MAX_RECIPE_BYTES = 256 * 1024
MAX_DISCOVERY_BYTES = 256 * 1024
TEMPLATES = [
    {"id": "text-to-image", "description": "Checkpoint-based text-to-image; no LoRAs"},
    {"id": "text-to-image-lora", "description": "Text-to-image with an ordered LoRA chain"},
]


class Lora(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    strength_model: float = Field(default=1, ge=-20, le=20, allow_inf_nan=False)
    strength_clip: float = Field(default=1, ge=-20, le=20, allow_inf_nan=False)

    _name = field_validator("name")(model_name)


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    checkpoint: str
    positive_prompt: str = Field(min_length=1, max_length=20000)
    negative_prompt: str = Field(default="", max_length=20000)
    width: int = Field(default=512, ge=64, le=4096, multiple_of=8, strict=True)
    height: int = Field(default=512, ge=64, le=4096, multiple_of=8, strict=True)
    seed: int = Field(default=0, ge=0, le=2**64 - 1, strict=True)
    steps: int = Field(default=20, ge=1, le=150, strict=True)
    cfg: float = Field(default=7, ge=0, le=100, allow_inf_nan=False)
    sampler: str = Field(default="euler", pattern=r"^[a-zA-Z0-9_]+$", max_length=80)
    scheduler: str = Field(default="normal", pattern=r"^[a-zA-Z0-9_]+$", max_length=80)
    denoise: float = Field(default=1, ge=0, le=1, allow_inf_nan=False)
    loras: Annotated[tuple[Lora, ...], Field(max_length=16)] = ()

    _checkpoint = field_validator("checkpoint")(model_name)


class Recipe(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal[1] = 1
    template: Template
    parameters: Parameters


class RegisteredRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal[7] = 7
    template: Literal["registered-comfy"] = "registered-comfy"
    definition_id: str = Field(pattern=r"^comfy-[a-f0-9]{64}$")
    parameters: Parameters
    reference_image: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")


class Conditioning(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    character_adapter: str | None = None
    style_adapter: str | None = None
    clip_vision: str | None = None
    controlnet: str | None = None
    character_strength: float = Field(default=0.8, ge=0, le=5, allow_inf_nan=False, strict=True)
    style_strength: float = Field(default=0.6, ge=0, le=5, allow_inf_nan=False, strict=True)
    control_strength: float = Field(default=1, ge=0, le=2, allow_inf_nan=False, strict=True)
    character_start: float = Field(default=0, ge=0, le=1, allow_inf_nan=False, strict=True)
    character_end: float = Field(default=1, ge=0, le=1, allow_inf_nan=False, strict=True)
    style_start: float = Field(default=0, ge=0, le=1, allow_inf_nan=False, strict=True)
    style_end: float = Field(default=1, ge=0, le=1, allow_inf_nan=False, strict=True)
    control_start: float = Field(default=0, ge=0, le=1, allow_inf_nan=False, strict=True)
    control_end: float = Field(default=1, ge=0, le=1, allow_inf_nan=False, strict=True)

    @field_validator("character_adapter", "style_adapter", "clip_vision", "controlnet")
    @classmethod
    def names(cls, value):
        return model_name(value) if value is not None else None

    @model_validator(mode="after")
    def intervals(self):
        for role in ("character", "style", "control"):
            if getattr(self, role + "_start") >= getattr(self, role + "_end"):
                raise ValueError("Reference start must precede end")
        if bool(self.character_adapter or self.style_adapter) != bool(self.clip_vision):
            raise ValueError("IPAdapter requires an explicit CLIP Vision model")
        return self


class ReferenceRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal[8] = 8
    template: Literal["registered-comfy"] = "registered-comfy"
    definition_id: str = Field(pattern=r"^comfy-[a-f0-9]{64}$")
    parameters: Parameters
    conditioning: Conditioning
    images: dict[str, str] = Field(min_length=1, max_length=4)

    @field_validator("images")
    @classmethod
    def references(cls, value):
        import re

        if set(value) - {"initial_image", "character_image", "style_image", "control_image"} or any(
            re.fullmatch(r"[a-f0-9]{32}", v) is None for v in value.values()
        ):
            raise ValueError("Invalid managed reference images")
        return value


class DeclaredRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    schema_version: Literal[10] = 10
    template: Literal["registered-comfy"] = "registered-comfy"
    definition_id: str = Field(pattern=r"^comfy-[a-f0-9]{64}$")
    parameters: dict[str, Any] = Field(max_length=64)
    images: dict[str, str] = Field(default_factory=dict, max_length=MAX_SOURCES)


class VideoRecipe(DeclaredRecipe):
    images: dict[str, str] = Field(default_factory=dict, max_length=4)
    schema_version: Literal[11] = 11
    template: Literal["registered-video"] = "registered-video"


AnyRecipe = (
    VideoRecipe
    | DeclaredRecipe
    | Recipe
    | RegisteredRecipe
    | ReferenceRecipe
    | ReferenceSpeechRecipe
    | SpeechRecipe
    | TranscriptionRecipe
    | RifeRecipe
    | SeedVRRecipe
    | SeedVCRecipe
    | NanoRecipe
    | OmniRecipe
    | NativeMusicRecipe
)
NATIVE_RECIPES = (
    NanoRecipe,
    OmniRecipe,
    NativeMusicRecipe,
    SpeechRecipe,
    TranscriptionRecipe,
    SeedVCRecipe,
    *POST_RECIPES,
)


def builtin_descriptors() -> list[dict]:
    """Graph-free descriptions of the existing builtin contracts."""
    properties = Parameters.model_json_schema()["properties"]
    parameters = {}
    for name, schema in properties.items():
        if name == "loras":
            continue
        spec = {
            k: v
            for k, v in schema.items()
            if k in {"type", "default", "minimum", "maximum", "minLength", "maxLength", "pattern"}
        }
        for source, target in (("minLength", "min_length"), ("maxLength", "max_length")):
            if source in spec:
                spec[target] = spec.pop(source)
        if "multipleOf" in schema:
            spec["multiple_of"] = int(schema["multipleOf"])
        parameters[name] = {
            **spec,
            "role": name,
            "required": name in properties and "default" not in schema,
        }
    parameters["checkpoint"]["model_kind"] = "checkpoint"
    loras = {
        "type": "ordered_loras",
        "role": "loras",
        "max_items": 16,
        "model_kind": "lora",
        "items": {
            "name": {"type": "string", "model_kind": "lora"},
            "strength_model": {"type": "number", "minimum": -20, "maximum": 20, "default": 1},
            "strength_clip": {"type": "number", "minimum": -20, "maximum": 20, "default": 1},
        },
    }
    return [
        {
            **template,
            "kind": "builtin",
            "metadata_schema_version": 2,
            "version": 1,
            "name": template["id"],
            "provider_id": "comfyui",
            "capability_id": "image.generate",
            "image": {
                "profile": "image-v1",
                "mode": "txt2img",
                "dimensions": {"mode": "parameters"},
            },
            "readiness": {
                "state": "ready",
                "basis": "builtin_compatibility",
                "descriptor_revision": 1,
            },
            "parameters": {
                **parameters,
                "loras": {
                    **loras,
                    "min_items": 1 if template["id"].endswith("-lora") else 0,
                    "max_items": 16 if template["id"].endswith("-lora") else 0,
                    "required": template["id"].endswith("-lora"),
                },
            },
        }
        for template in TEMPLATES
    ]


def build_prompt(recipe: Recipe, catalog: ModelCatalog) -> dict:
    p = recipe.parameters
    catalog.require("checkpoint", p.checkpoint)
    if recipe.template == "text-to-image" and p.loras:
        raise ValueError("Use text-to-image-lora for LoRAs")
    if recipe.template == "text-to-image-lora" and not p.loras:
        raise ValueError("text-to-image-lora requires at least one LoRA")
    nodes = {"1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": p.checkpoint}}}
    model, clip = ["1", 0], ["1", 1]
    for index, lora in enumerate(p.loras, start=10):
        catalog.require("lora", lora.name)
        key = str(index)
        nodes[key] = {
            "class_type": "LoraLoader",
            "inputs": {
                "model": model,
                "clip": clip,
                "lora_name": lora.name,
                "strength_model": lora.strength_model,
                "strength_clip": lora.strength_clip,
            },
        }
        model, clip = [key, 0], [key, 1]
    nodes.update(
        {
            "2": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": p.positive_prompt, "clip": clip},
            },
            "3": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": p.negative_prompt, "clip": clip},
            },
            "4": {
                "class_type": "EmptyLatentImage",
                "inputs": {"width": p.width, "height": p.height, "batch_size": 1},
            },
            "5": {
                "class_type": "KSampler",
                "inputs": {
                    "model": model,
                    "positive": ["2", 0],
                    "negative": ["3", 0],
                    "latent_image": ["4", 0],
                    "seed": p.seed,
                    "steps": p.steps,
                    "cfg": p.cfg,
                    "sampler_name": p.sampler,
                    "scheduler": p.scheduler,
                    "denoise": p.denoise,
                },
            },
            "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
            "7": {
                "class_type": "SaveImage",
                "inputs": {"images": ["6", 0], "filename_prefix": "flamoris"},
            },
        }
    )
    return nodes


def checked_id(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{32}", value):
        raise ValueError("Invalid workflow or job ID")
    return value


def atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def decode_recipe(content: bytes) -> dict:
    """Retain strict JSON parsing independently of retired definition machinery."""

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate recipe key")
            result[key] = value
        return result

    def constant(_value):
        raise ValueError("Nonfinite recipe value")

    return json.loads(content, object_pairs_hook=pairs, parse_constant=constant)


class RetiredRecipeError(ValueError):
    """A fixed public rejection; old recipes never fall back to builtin execution."""


class WorkflowStore:
    """Original builtin/native parameter recipes; custom graph definitions are retired."""

    def __init__(
        self,
        catalog: ModelCatalog,
        directory: Path,
        *,
        speech_enabled=False,
        speech_http=False,
        native_music_config=None,
        transcription_enabled=False,
        postprocess_templates=(),
        nano_enabled=False,
        omni_enabled=False,
        seedvc_enabled=False,
        declared_comfy_nodes=(),
    ):
        self.catalog = catalog
        self.directory = directory
        self._recipes: dict[str, AnyRecipe] = {}
        self.speech_enabled = speech_enabled
        self.speech_http = speech_http
        self.native_music_config = native_music_config
        self.transcription_enabled = transcription_enabled
        self.postprocess_templates = tuple(postprocess_templates)
        self.nano_enabled = nano_enabled
        self.omni_enabled = omni_enabled
        self.seedvc_enabled = seedvc_enabled
        from .registered_comfy import ComfyDefinitions

        self.definitions = ComfyDefinitions(
            directory, catalog=catalog, allowed_nodes=declared_comfy_nodes
        )

    def build(
        self,
        template: str,
        parameters: Parameters | dict[str, Any],
        definition_version: int | None = None,
        definition_digest: str | None = None,
        require_ready: bool = False,
    ) -> dict:
        # Keep old optional wire arguments so callers receive a clear retirement
        # error rather than losing readiness gates through silent fallback.
        if type(require_ready) is not bool or (
            definition_version is not None and type(definition_version) is not int
        ):
            raise ValueError("Invalid build preconditions")
        registered = template.startswith("comfy-")
        if registered:
            if definition_version not in (None, 1) or definition_digest not in (None, template[6:]):
                raise ValueError("ComfyWorkFlow definition pin mismatch")
            if require_ready:
                raise ValueError("Live ComfyWorkFlow qualification is not available")
        elif definition_version is not None or definition_digest is not None or require_ready:
            raise RetiredRecipeError(
                "Custom definitions and attestation are retired; use builtin recipes"
            )
        if template == "music-generate":
            raise RetiredRecipeError("Standalone music generation is retired")
        native = {
            SPEECH_TEMPLATE: (self.speech_enabled, SpeechRecipe),
            SPEECH_REFERENCE_TEMPLATE: (
                self.speech_enabled and self.speech_http,
                ReferenceSpeechRecipe,
            ),
            TRANSCRIPTION_TEMPLATE: (self.transcription_enabled, TranscriptionRecipe),
            RIFE_TEMPLATE: (RIFE_TEMPLATE in self.postprocess_templates, RifeRecipe),
            SEED_TEMPLATE: (SEED_TEMPLATE in self.postprocess_templates, SeedVRRecipe),
            "nano-banana-3": (self.nano_enabled, NanoRecipe),
            "gemini-omni-1.2-flash": (self.omni_enabled, OmniRecipe),
            SEEDVC_TEMPLATE: (self.seedvc_enabled, SeedVCRecipe),
        }
        if template in NATIVE_MUSIC_TEMPLATES:
            if self.native_music_config is None:
                raise ValueError("Native Music recipe is disabled")
            recipe = NativeMusicRecipe(
                template=template,
                profile_digest=self.native_music_config.digest,
                parameters=parameters,
            )
            if template == "music-compose" and recipe.parameters.score_source != "generate":
                raise ValueError("Composition requires generated score mode")
            if template != "music-compose":
                recipe.parameters.node_parameters(
                    **self.native_music_config.policy.parameter_limits()
                )
            prompt = None
        elif registered:
            recipe = self.definitions.build(template, parameters)
            prompt = self.prompt(recipe)
        elif template in native:
            enabled, recipe_type = native[template]
            if not enabled:
                raise ValueError("Native recipe is disabled")
            recipe = recipe_type(parameters=parameters)
            prompt = None
        elif template in ("text-to-image", "text-to-image-lora"):
            recipe = Recipe(template=template, parameters=Parameters.model_validate(parameters))
            prompt = build_prompt(recipe, self.catalog)
        else:
            raise RetiredRecipeError(
                "Custom ComfyWorkFlow definitions are retired; unknown builtin recipe"
            )
        if len(self._recipes) >= 1024:
            raise ValueError("Recipe session is full; save needed recipes and restart")
        workflow_id = uuid4().hex
        self._recipes[workflow_id] = recipe
        return {
            "workflow_id": workflow_id,
            **recipe.model_dump(mode="json"),
            "prompt": prompt,
            **(
                {
                    "speech": speech_profile(
                        self.speech_http, isinstance(recipe, ReferenceSpeechRecipe)
                    )
                }
                if isinstance(recipe, SpeechRecipe)
                else {}
            ),
            **(
                {"transcription": transcription_profile()}
                if isinstance(recipe, TranscriptionRecipe)
                else {}
            ),
        }

    def get(self, workflow_id: str) -> AnyRecipe:
        checked_id(workflow_id)
        if workflow_id in self._recipes:
            return self._recipes[workflow_id]
        path = self.directory / f"{workflow_id}.json"
        if path.is_symlink() or not path.is_file():
            raise ValueError("Unknown workflow ID")
        if path.stat().st_size > MAX_RECIPE_BYTES:
            raise ValueError("Saved recipe is too large")
        try:
            data = decode_recipe(path.read_bytes())
        except (ValueError, UnicodeError) as exc:
            raise ValueError("Invalid saved recipe") from exc
        return self.parse(data)

    def parse(self, data: dict) -> AnyRecipe:
        if not isinstance(data, dict):
            raise ValueError("Invalid saved recipe")
        schema = data.get("schema_version", 1)
        if type(schema) is not int:
            raise ValueError("Invalid recipe schema")
        if schema == 15:
            recipe = NativeMusicRecipe.model_validate(data)
            self._require_supported_recipe(recipe)
            return recipe
        if schema in RETIRED_SCHEMAS:
            raise RetiredRecipeError("Saved recipe schema is retired")
        if schema == 11:
            return VideoRecipe.model_validate(data)
        if schema == 10:
            return DeclaredRecipe.model_validate(data)
        if schema == 7:
            return RegisteredRecipe.model_validate(data)
        if schema == 8:
            return ReferenceRecipe.model_validate(data)
        native = {
            4: (self.speech_enabled, SpeechRecipe),
            9: (self.speech_enabled and self.speech_http, ReferenceSpeechRecipe),
            6: (self.transcription_enabled, TranscriptionRecipe),
            13: (RIFE_TEMPLATE in self.postprocess_templates, RifeRecipe),
            14: (SEED_TEMPLATE in self.postprocess_templates, SeedVRRecipe),
            16: (self.nano_enabled, NanoRecipe),
            17: (self.omni_enabled, OmniRecipe),
            12: (self.seedvc_enabled, SeedVCRecipe),
        }
        if schema in native:
            enabled, recipe_type = native[schema]
            if not enabled:
                raise ValueError("Native recipe is disabled")
            return recipe_type.model_validate(data)
        return Recipe.model_validate(data)

    def _require_supported_recipe(self, recipe: AnyRecipe) -> None:
        """Recheck enabled native routes without mutable provider graph authority."""
        if isinstance(recipe, NativeMusicRecipe):
            if (
                self.native_music_config is None
                or recipe.profile_digest != self.native_music_config.digest
            ):
                raise ValueError("Native Music profile changed or disabled")
            return
        if isinstance(recipe, NATIVE_RECIPES):
            enabled = {
                SpeechRecipe: self.speech_enabled,
                ReferenceSpeechRecipe: self.speech_enabled and self.speech_http,
                TranscriptionRecipe: self.transcription_enabled,
                RifeRecipe: RIFE_TEMPLATE in self.postprocess_templates,
                SeedVRRecipe: SEED_TEMPLATE in self.postprocess_templates,
                NanoRecipe: self.nano_enabled,
                OmniRecipe: self.omni_enabled,
                SeedVCRecipe: self.seedvc_enabled,
            }[type(recipe)]
            if not enabled:
                raise ValueError("Native recipe is disabled")
        elif not isinstance(recipe, (Recipe, RegisteredRecipe, ReferenceRecipe, DeclaredRecipe)):
            raise RetiredRecipeError("Custom ComfyWorkFlow recipe execution is retired")

    def prompt(self, recipe: AnyRecipe, job_id: str | None = None) -> dict:
        if isinstance(recipe, NATIVE_RECIPES):
            raise ValueError("Native recipe has no ComfyUI prompt")
        self._require_supported_recipe(recipe)
        if isinstance(recipe, DeclaredRecipe):
            return self.definitions.prompt(recipe, job_id)
        if isinstance(recipe, (RegisteredRecipe, ReferenceRecipe)):
            self.catalog.require("checkpoint", recipe.parameters.checkpoint)
            if isinstance(recipe, ReferenceRecipe):
                from .reference_comfy import MODEL_KINDS

                for key, kind in MODEL_KINDS.items():
                    value = getattr(recipe.conditioning, key)
                    if value:
                        self.catalog.require(kind, value)
            return self.definitions.prompt(recipe, job_id)
        prompt = build_prompt(recipe, self.catalog)
        if job_id is not None:
            prompt["7"]["inputs"]["filename_prefix"] = f"flamoris/{job_id}"
        return prompt

    def routing(self, recipe: AnyRecipe) -> tuple[str, str]:
        self._require_supported_recipe(recipe)
        if isinstance(recipe, NativeMusicRecipe):
            return NATIVE_MUSIC_PROVIDER, recipe.operation
        if isinstance(recipe, NATIVE_RECIPES):
            return {
                SpeechRecipe: (SPEECH_PROVIDER, SPEECH_CAPABILITY),
                ReferenceSpeechRecipe: (SPEECH_PROVIDER, SPEECH_CAPABILITY),
                TranscriptionRecipe: (TRANSCRIPTION_PROVIDER, TRANSCRIPTION_CAPABILITY),
                RifeRecipe: ("comfyui", POSTPROCESS_CAPABILITY),
                SeedVRRecipe: ("comfyui", POSTPROCESS_CAPABILITY),
                NanoRecipe: ("gemini", "image.generate"),
                OmniRecipe: ("gemini-omni", "video.generate"),
                SeedVCRecipe: (SEEDVC_PROVIDER, SEEDVC_CAPABILITY),
            }[type(recipe)]
        if isinstance(recipe, VideoRecipe):
            return "comfyui", "video.generate"
        return "comfyui", "image.generate"

    def save(self, workflow_id: str) -> dict:
        recipe = self.get(workflow_id)
        path = self.directory / f"{workflow_id}.json"
        content = recipe.model_dump_json(indent=2).encode()
        if len(content) > MAX_RECIPE_BYTES:
            raise ValueError("Saved recipe is too large")
        atomic_write(path, content)
        return {"workflow_id": workflow_id, "file": str(path), "saved": True}

    def list(self) -> dict:
        descriptors = builtin_descriptors()
        if self.speech_enabled:
            if self.speech_http:
                descriptors.append(reference_speech_descriptor())
            descriptors.append(speech_descriptor(self.speech_http))
        if self.native_music_config is not None:
            descriptors.extend(
                native_music_descriptor(self.native_music_config, t) for t in NATIVE_MUSIC_TEMPLATES
            )
        if self.transcription_enabled:
            descriptors.append(transcription_descriptor())
        descriptors.extend(
            postprocess_descriptor(template) for template in self.postprocess_templates
        )
        if self.nano_enabled:
            descriptors.append(nano_descriptor())
        if self.omni_enabled:
            descriptors.append(omni_descriptor())
        if self.seedvc_enabled:
            descriptors.append(seedvc_descriptor())
        saved = []
        for path in sorted(self.directory.glob("*.json")):
            if re.fullmatch(r"[0-9a-f]{32}", path.stem) and not path.is_symlink():
                saved.append(path.stem)
        # Saved IDs remain discoverable, including retired recipes. Listing never
        # executes/reinterprets/deletes them; get/build report explicit retirement.
        result = {
            "templates": TEMPLATES,
            "descriptors": descriptors + self.definitions.list(),
            "definitions": self.definitions.list(),
            "built_workflows": list(self._recipes),
            "saved_workflows": saved,
        }
        if len(json.dumps(result, indent=2).encode("utf-8")) > MAX_DISCOVERY_BYTES:
            raise ValueError("Recipe discovery exceeds byte limit")
        return result
