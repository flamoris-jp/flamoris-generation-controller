"""Fixed, operator-approved ComfyUI video postprocessing recipes and media graph."""

import io
import re
from fractions import Fraction
from types import SimpleNamespace
from typing import Literal

import av
from pydantic import BaseModel, ConfigDict, Field

from .declared_comfy import widget, widget_definition
from .video import owned_video_output, video_node_specs
from .video_input import MAX_VIDEO_INPUT_BYTES, validate_video_input
from .video_postprocess import Clip, pad_rife_frame, rife_plan, seedvr2_output
from .video_remux import audio_packet_manifest, preserve_original_audio

CAPABILITY = "video.postprocess"
RIFE_TEMPLATE = "video-interpolate"
SEED_TEMPLATE = "video-upscale"
COMMON_NODES = {"LoadVideo", "GetVideoComponents", "CreateVideo", "SaveVideo"}
RIFE_NODES = COMMON_NODES | {"RIFE VFI", "ImageCrop", "ImageFromBatch", "ImageBatch"}
SEED_NODES = COMMON_NODES | {"SeedVR2LoadDiTModel", "SeedVR2LoadVAEModel", "SeedVR2VideoUpscaler"}
MAX_BATCH_PIXELS = 1920 * 1080 * 96
PROFILES = {
    RIFE_TEMPLATE: "rife426-2x-v1",
    SEED_TEMPLATE: "seedvr2-3b-wavelet-v1",
}


class RifeParameters(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    source_video: str = Field(pattern=r"^[a-f0-9]{32}$")


class SeedVRParameters(RifeParameters):
    width: int = Field(ge=64, le=1920, multiple_of=2)
    height: int = Field(ge=64, le=1920, multiple_of=2)
    seed: int = Field(default=42, ge=0, le=4294967295)


class RifeRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    schema_version: Literal[13] = 13
    template: Literal["video-interpolate"] = RIFE_TEMPLATE
    parameters: RifeParameters


class SeedVRRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    schema_version: Literal[14] = 14
    template: Literal["video-upscale"] = SEED_TEMPLATE
    parameters: SeedVRParameters


POST_RECIPES = (RifeRecipe, SeedVRRecipe)


def enabled_templates(settings):
    approved = set(settings.declared_comfy_nodes)
    return tuple(
        template
        for template, digest, nodes in (
            (RIFE_TEMPLATE, settings.rife_comfy_manifest, RIFE_NODES),
            (SEED_TEMPLATE, settings.seedvr2_comfy_manifest, SEED_NODES),
        )
        if digest and nodes <= approved
    )


def manifest(settings, recipe):
    return (
        settings.rife_comfy_manifest
        if isinstance(recipe, RifeRecipe)
        else settings.seedvr2_comfy_manifest
    )


def descriptor(template):
    schema = RifeRecipe if template == RIFE_TEMPLATE else SeedVRRecipe
    model = RifeParameters if template == RIFE_TEMPLATE else SeedVRParameters
    params = {}
    for name, spec in model.model_json_schema()["properties"].items():
        params[name] = {
            **{
                k: v
                for k, v in spec.items()
                if k in {"type", "default", "minimum", "maximum", "multipleOf"}
            },
            "required": "default" not in spec,
            "role": name,
        }
    params["source_video"].update(type="managed_input", media_types=["video/mp4"])
    return {
        "id": template,
        "name": "RIFE 4.26 2x" if template == RIFE_TEMPLATE else "SeedVR2 3B upscale",
        "kind": "native",
        "metadata_schema_version": 2,
        "schema_version": schema.model_fields["schema_version"].default,
        "version": 1,
        "provider_id": "comfyui",
        "capability_id": CAPABILITY,
        "parameters": params,
        "input_roles": [
            {"parameter": "source_video", "role": "source_video", "media_kind": "video"}
        ],
        "output_roles": [{"port": "video", "role": "video_clip", "media_kind": "video"}],
        "postprocess": {"profile": PROFILES[template]},
        "qualification": "configured-comfy-contract",
        "readiness": {"status": "not-attested"},
    }


def clip_from(data):
    meta = validate_video_input(data)
    return Clip(**{key: meta[key] for key in ("width", "height", "fps", "frames")})


def target_clip(recipe, source):
    if isinstance(recipe, RifeRecipe):
        plan = rife_plan(source)
        padded_pixels = plan.padded_width * plan.padded_height * source.frames
        if padded_pixels > MAX_BATCH_PIXELS + 1920 * 64 * 96:
            raise ValueError("RIFE batch pixel budget exceeded")
        output = plan.output
    else:
        output = seedvr2_output(source, recipe.parameters.width, recipe.parameters.height)
    if (
        source.frames > 96
        or source.width * source.height * source.frames > MAX_BATCH_PIXELS
        or output.width * output.height * output.frames > 2 * MAX_BATCH_PIXELS
        or isinstance(recipe, SeedVRRecipe)
        and output.width * output.height * output.frames > MAX_BATCH_PIXELS
    ):
        raise ValueError("Initial postprocess batch budget exceeded")
    return output


class BoundedBuffer(io.BytesIO):
    def write(self, data):
        if self.tell() + len(data) > MAX_VIDEO_INPUT_BYTES:
            raise ValueError("Padded video exceeds byte limit")
        return super().write(data)


def prepare_provider_input(recipe, data, source):
    """Keep original bytes separately; pad RIFE frames without lossy re-encoding."""
    if not isinstance(recipe, RifeRecipe):
        return data
    plan = rife_plan(source)
    if (source.width, source.height) == (plan.padded_width, plan.padded_height):
        return data
    buffer = BoundedBuffer()
    count = 0
    try:
        with (
            av.open(io.BytesIO(data), mode="r", format="mov") as original,
            av.open(buffer, mode="w", format="mp4") as output,
        ):
            stream = output.add_stream("libx264rgb", rate=source.fps, options={"crf": "0"})
            stream.width, stream.height = plan.padded_width, plan.padded_height
            stream.pix_fmt = "rgb24"
            for frame in original.decode(video=0):
                image = pad_rife_frame(frame.to_image().convert("RGB"), plan)
                padded = av.VideoFrame.from_image(image)
                padded.pts = count
                padded.time_base = Fraction(1, source.fps)
                count += 1
                if count > source.frames:
                    raise ValueError("Unexpected source frame count")
                output.mux(stream.encode(padded))
            output.mux(stream.encode(None))
    except av.error.FFmpegError:
        raise ValueError("Lossless RIFE padding could not be encoded") from None
    if count != source.frames:
        raise ValueError("Incomplete source frame sequence")
    return buffer.getvalue()


def build_prompt(recipe, job_id, source, output):
    if not re.fullmatch(r"[a-f0-9]{32}", job_id):
        raise ValueError("Invalid postprocess job identity")

    def node(cls, **inputs):
        return {"class_type": cls, "inputs": inputs}

    graph = {
        "1": node("LoadVideo", file="$source_video"),
        "2": node("GetVideoComponents", video=["1", 0]),
    }
    if isinstance(recipe, RifeRecipe):
        graph.update(
            {
                "3": node(
                    "RIFE VFI",
                    ckpt_name="rife426.pth",
                    frames=["2", 0],
                    clear_cache_after_n_frames=1,
                    multiplier=2,
                    fast_mode=True,
                    ensemble=False,
                    scale_factor=1.0,
                    dtype="float32",
                    torch_compile=False,
                    batch_size=1,
                ),
                "4": node(
                    "ImageCrop", image=["3", 0], width=source.width, height=source.height, x=0, y=0
                ),
                "5": node(
                    "ImageFromBatch", image=["4", 0], batch_index=2 * source.frames - 2, length=1
                ),
                "6": node("ImageBatch", image1=["4", 0], image2=["5", 0]),
            }
        )
        frames = ["6", 0]
    else:
        graph.update(
            {
                "3": node(
                    "SeedVR2LoadDiTModel",
                    model="seedvr2_ema_3b_fp16.safetensors",
                    device="cuda:0",
                    offload_device="cpu",
                    blocks_to_swap=32,
                    swap_io_components=True,
                    cache_model=False,
                    attention_mode="sdpa",
                ),
                "4": node(
                    "SeedVR2LoadVAEModel",
                    model="ema_vae_fp16.safetensors",
                    device="cuda:0",
                    offload_device="cpu",
                    cache_model=False,
                    encode_tiled=True,
                    encode_tile_size=256,
                    encode_tile_overlap=64,
                    decode_tiled=True,
                    decode_tile_size=256,
                    decode_tile_overlap=64,
                ),
                "5": node(
                    "SeedVR2VideoUpscaler",
                    image=["2", 0],
                    dit=["3", 0],
                    vae=["4", 0],
                    seed=recipe.parameters.seed,
                    resolution=min(output.width, output.height),
                    max_resolution=max(output.width, output.height),
                    batch_size=5,
                    uniform_batch_size=True,
                    color_correction="wavelet",
                    offload_device="cpu",
                    enable_debug=False,
                ),
            }
        )
        frames = ["5", 0]
    graph["8"] = node("CreateVideo", images=frames, fps=output.fps)
    graph["9"] = node(
        "SaveVideo",
        video=["8", 0],
        filename_prefix="flamoris/" + job_id,
        format="mp4",
        codec="h264",
    )
    return graph


def _video_file_selector(definition):
    """Accept an empty native upload selector before the managed file is copied."""
    if (
        isinstance(definition, list)
        and len(definition) == 2
        and definition[0] == "COMBO"
        and isinstance(definition[1], dict)
        and definition[1].get("options") == []
        and definition[1].get("video_upload") is True
    ):
        definition = ["COMBO", {**definition[1], "options": ["$source_video"]}]
    kind, _ = widget_definition(definition)
    if not isinstance(kind, list):
        raise ValueError("LoadVideo file selector changed")


def validate_installed(graph, specs):
    """Validate exact fixed graph against live interfaces; no caller graph accepted."""
    if set(specs) != {node["class_type"] for node in graph.values()}:
        raise ValueError("Postprocess node set changed")
    save = specs["SaveVideo"]["input"]["required"]["format"]
    if save[0] == "COMFY_DYNAMICCOMBO_V3":
        graph["9"]["inputs"]["format.codec"] = graph["9"]["inputs"].pop("codec")
        decl = SimpleNamespace(
            output=SimpleNamespace(node="9"),
            constants=[
                SimpleNamespace(node="9", input="format"),
                SimpleNamespace(node="9", input="format.codec"),
            ],
        )
        specs = video_node_specs(graph, decl, specs)
    for node_id, node in graph.items():
        cls = node["class_type"]
        spec = specs[cls]
        required = spec["input"].get("required", {})
        optional = spec["input"].get("optional", {})
        fields = {**required, **optional}
        if not set(required) <= set(node["inputs"]) <= set(fields) or bool(
            spec.get("output_node")
        ) != (node_id == "9"):
            raise ValueError("Postprocess node interface changed")
        for name, value in node["inputs"].items():
            definition = fields[name]
            if isinstance(value, list):
                upstream = specs[graph[value[0]]["class_type"]]["output"][value[1]]
                if definition[0] != upstream:
                    raise ValueError("Postprocess typed connection changed")
            elif cls == "LoadVideo":
                _video_file_selector(definition)
            else:
                widget(value, definition, where=f"{cls}.{name}")


def output_item(raw, job_id):
    items = raw.get("outputs", [])
    if len(items) != 1 or items[0].get("node_id") != "9":
        raise ValueError("Expected one postprocessed video")
    owned_video_output(items[0], job_id)
    return items[0]


def finalize(source_data, provider_data, source, output):
    expected = {
        "width": output.width,
        "height": output.height,
        "fps": output.fps,
        "frames": output.frames,
        "has_audio": False,
    }
    if validate_video_input(provider_data) != expected or output.duration != source.duration:
        raise ValueError("Provider clip does not match expected geometry, count or duration")
    return preserve_original_audio(source_data, provider_data)


def verify_final(source_data, data, output):
    source_meta = validate_video_input(source_data)
    expected = {
        "width": output.width,
        "height": output.height,
        "fps": output.fps,
        "frames": output.frames,
        "has_audio": source_meta["has_audio"],
    }
    if validate_video_input(data) != expected:
        raise ValueError("Final postprocess geometry or audio does not match")
    if expected["has_audio"] and audio_packet_manifest(data) != audio_packet_manifest(source_data):
        raise ValueError("Final postprocess audio packet identity changed")
