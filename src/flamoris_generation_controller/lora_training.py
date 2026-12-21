"""One bounded, opt-in sheet training graph. No filesystem or queue authority."""

import hashlib
import json
import math
import re
from typing import Literal

from pydantic import Field, field_validator

from .declared_comfy import Strict
from .models import model_name

PROFILE = {"profile": "lora-sheet-v1"}
TRAINING = {"TrainLoraNode", "SaveLoRA"}

MAX_SOURCES = 32
MAX_CROPS = 32
# TrainLoraNode parses the prior step count from the filename before loading.
# Bind the immutable selector to a receipt. Registry verifies the full digest.
PARENT_PATTERN = r"^ft_([0-9a-f]{32})_([1-9][0-9]{0,8})_steps_[0-9a-f]{32}\.safetensors$"


def continuation_name(row):
    total = row.get("total_steps", row["steps"])
    return f"ft_{row['job_id']}_{total}_steps_{row['sha256'][:32]}.safetensors"


def lineage(params):
    name = params.get("existing_lora", "[None]")
    if name == "[None]":
        return {}
    match = re.fullmatch(PARENT_PATTERN, name)
    if not match:
        raise ValueError("Expected a registered continuation_name")
    total = int(match[2]) + params["steps"]
    if total > 999_999_999:
        raise ValueError("Cumulative training steps exceed supported range")
    return {"parent_job_id": match[1], "existing_lora": name, "total_steps": total}


def saved_steps(training):
    return lineage(training).get("total_steps", training["steps"])


# Checkpoint, train/save/apply and ten preview nodes, one loader per source,
# four operations per crop, then two joins per additional crop.
MAX_NODES = 13 + MAX_SOURCES + 4 * MAX_CROPS + 2 * (MAX_CROPS - 1)


def source_node(index):
    # Preserve every original graph ID. Nodes 7–18 and 100–415 are reserved.
    return index + 1 if index <= 4 else 500 + index


def source_role(index):
    return "sheet" if index == 1 else f"sheet{index}"


def training_summary(graph):
    params = graph["7"]["inputs"]
    return {
        "sources": sum(node["class_type"] == "LoadImage" for node in graph.values()),
        "crops": sum(node["class_type"] == "ImageCrop" for node in graph.values()),
        "resolution": graph["101"]["inputs"]["width"],
        **{key: params[key] for key in ("rank", "steps", "seed")},
        **lineage(params),
    }


class Crop(Strict):
    source: int = Field(default=1, ge=1, le=MAX_SOURCES)
    x: int = Field(ge=0, le=4095)
    y: int = Field(ge=0, le=4095)
    side: int = Field(ge=32, le=2048)
    caption: str = Field(min_length=1, max_length=512)


class Sheet(Strict):
    existing_lora: str = "[None]"
    checkpoint: str = Field(min_length=1, max_length=256)
    crops: list[Crop] = Field(min_length=1, max_length=MAX_CROPS)
    preview: str = Field(min_length=1, max_length=512)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    resolution: Literal[256, 512, 768, 1024] = 256
    steps: int = Field(default=96, ge=1, le=480)
    rank: int = Field(default=2, ge=1, le=4)

    @field_validator("resolution", mode="before")
    @classmethod
    def integer_size(cls, value):
        if type(value) is not int:
            raise ValueError("Training resolution must be an integer (256, 512, 768 or 1024)")
        return value


def compile_sheet(data):
    s = Sheet.model_validate(data)
    model_name(s.checkpoint)
    lineage({"existing_lora": s.existing_lora, "steps": s.steps})
    graph = {}

    def add(n, kind, **inputs):
        graph[str(n)] = {"class_type": kind, "inputs": inputs}
        return [str(n), 0]

    base = add(1, "CheckpointLoaderSimple", ckpt_name=s.checkpoint)
    sources = {c.source for c in s.crops}
    if sources != set(range(1, len(sources) + 1)):
        raise ValueError("Use consecutive training sources starting at 1")
    bindings = {}
    sheets = {}
    for index in sorted(sources):
        role = source_role(index)
        sheets[index] = add(source_node(index), "LoadImage", image="$" + role)
        bindings[role] = {
            "type": "string",
            "role": "managed_input",
            "label": "Training sheet" if index == 1 else f"Training sheet {index}",
            "required": True,
            "targets": [{"node": str(source_node(index)), "input": "image"}],
        }
    vae, clip = ["1", 2], ["1", 1]
    latents = positive = None
    for i, c in enumerate(s.crops):
        n = 100 + 10 * i
        crop = add(
            n, "ImageCrop", image=sheets[c.source], x=c.x, y=c.y, width=c.side, height=c.side
        )
        scale = add(
            n + 1,
            "ImageScale",
            image=crop,
            upscale_method="bicubic",
            width=s.resolution,
            height=s.resolution,
            crop="disabled",
        )
        sample = add(n + 2, "VAEEncode", pixels=scale, vae=vae)
        caption = add(n + 3, "CLIPTextEncode", clip=clip, text=c.caption)
        if i:
            latents = add(n + 4, "LatentBatch", samples1=latents, samples2=sample)
            positive = add(
                n + 5, "ConditioningCombine", conditioning_1=positive, conditioning_2=caption
            )
        else:
            latents, positive = sample, caption

    trained = add(
        7,
        "TrainLoraNode",
        model=base,
        latents=latents,
        positive=positive,
        batch_size=1,
        grad_accumulation_steps=1,
        steps=s.steps,
        learning_rate=0.0001,
        rank=s.rank,
        optimizer="AdamW",
        loss_function="MSE",
        seed=s.seed,
        training_dtype="bf16",
        lora_dtype="bf16",
        quantized_backward=False,
        algorithm="LoRA",
        gradient_checkpointing=True,
        checkpoint_depth=2,
        offloading=True,
        existing_lora=s.existing_lora,
        bucket_mode=False,
        bypass_mode=True,
    )
    add(8, "SaveLoRA", lora=trained, steps=["7", 2], prefix="flamoris")
    adapted = add(9, "LoraModelLoader", model=base, lora=trained, strength_model=1.0, bypass=False)
    empty = add(10, "EmptyLatentImage", width=512, height=512, batch_size=1)
    neg = add(11, "CLIPTextEncode", clip=clip, text="low quality, blurry")
    pos = add(12, "CLIPTextEncode", clip=clip, text=s.preview)
    images = []
    for n, model in [(13, base), (15, adapted)]:
        noise = add(
            n,
            "KSampler",
            model=model,
            seed=s.seed,
            steps=20,
            cfg=5.0,
            sampler_name="euler",
            scheduler="normal",
            positive=pos,
            negative=neg,
            latent_image=empty,
            denoise=1.0,
        )
        images.append(add(n + 1, "VAEDecode", samples=noise, vae=vae))
    pair = add(17, "ImageBatch", image1=images[0], image2=images[1])
    add(18, "SaveImage", images=pair, filename_prefix="flamoris")
    constants = [
        {"node": n, "input": k}
        for n, node in graph.items()
        for k, v in node["inputs"].items()
        if not isinstance(v, list) and n not in {"1", "18"} and node["class_type"] != "LoadImage"
    ]
    return graph, {
        "output": {"node": "18"},
        "constants": constants,
        "parameters": {
            **bindings,
            "checkpoint": {
                "type": "string",
                "role": "model",
                "model_kind": "checkpoint",
                "label": "Training checkpoint",
                "default": s.checkpoint,
                "enum": [s.checkpoint],
                "targets": [{"node": "1", "input": "ckpt_name"}],
            },
        },
    }


def is_training(graph):
    return any(node["class_type"] in TRAINING for node in graph.values())


def check_graph(graph, decl):
    # Raw API graphs and persisted definitions must obey the same bounds as shorthand.
    try:

        def inputs(n):
            return graph[str(n)]["inputs"]

        sources = {str(source_node(i)): i for i in range(1, MAX_SOURCES + 1)}
        crops = [
            dict(
                source=sources[inputs(n)["image"][0]],
                x=inputs(n)["x"],
                y=inputs(n)["y"],
                side=inputs(n)["width"],
                caption=inputs(n + 3)["text"],
            )
            for n in range(100, 100 + 10 * MAX_CROPS, 10)
            if str(n) in graph
        ]
        expected, schema = compile_sheet(
            dict(
                checkpoint=inputs(1)["ckpt_name"],
                existing_lora=inputs(7)["existing_lora"],
                crops=crops,
                preview=inputs(12)["text"],
                resolution=inputs(101)["width"],
                **{k: inputs(7)[k] for k in ("seed", "rank", "steps")},
            )
        )
        parameters = schema["parameters"]
        if (
            decl.version == 1
            and decl.output.node == "18"
            and set(decl.parameters) == set(parameters)
            and (
                inputs(7)["existing_lora"] == "[None]"
                or decl.parameters["checkpoint"].enum == [inputs(1)["ckpt_name"]]
            )
            and all(
                spec.role == parameters[name]["role"]
                and spec.model_kind == parameters[name].get("model_kind")
                and [t.model_dump() for t in spec.targets] == parameters[name]["targets"]
                for name, spec in decl.parameters.items()
            )
            and json.dumps(graph, sort_keys=True) == json.dumps(expected, sort_keys=True)
        ):
            return
    except (IndexError, KeyError, TypeError, ValueError):
        pass
    raise ValueError("Only the bounded LoRA sheet graph is supported")


class TrainingInputError(ValueError):
    """Safe, actionable validation error for an operator-supplied training input."""


def check_dimensions(prompt, dimensions, source, role="sheet"):
    for node in prompt.values():
        if node["class_type"] == "ImageCrop":
            c = node["inputs"]
            if c["image"] != [source, 0]:
                continue
            if (
                c["x"] + c["width"] > dimensions["width"]
                or c["y"] + c["height"] > dimensions["height"]
            ):
                raise TrainingInputError(
                    f"Training crop outside sheet ({role}, "
                    f"{dimensions['width']}x{dimensions['height']})"
                )


def weight_prefix(job_id):
    if not re.fullmatch("[a-f0-9]{32}", job_id):
        raise ValueError("Invalid training job ID")
    return f"flamoris-lora/{job_id}/adapter"


def verify_header(header, payload_bytes, rank):
    """Check BF16 layout and paired adapter shapes without loading model code."""
    try:
        tensors = json.loads(header)
        tensors.pop("__metadata__", None)
        offset = pairs = 0
        for name, item in sorted(tensors.items(), key=lambda t: t[1]["data_offsets"][0]):
            shape = item["shape"]
            if (
                item["dtype"] != "BF16"
                or type(shape) is not list
                or len(shape) > 8
                or any(type(d) is not int or not 0 < d <= 2**30 for d in shape)
            ):
                raise ValueError
            end = offset + 2 * math.prod(shape)
            if item["data_offsets"] != [offset, end]:
                raise ValueError
            offset = end
            if name.endswith(".lora_down.weight"):
                up = tensors[name.removesuffix(".lora_down.weight") + ".lora_up.weight"]
                if len(shape) < 2 or shape[0] != rank or up["shape"][1] != rank:
                    raise ValueError
                pairs += 1
        if not pairs or offset != payload_bytes:
            raise ValueError
        return pairs
    except (KeyError, TypeError, ValueError, AttributeError, IndexError, RecursionError):
        raise ValueError("Invalid LoRA weight layout") from None


async def receipt(client, job_id, training):
    """Read only the first save in the job's private output namespace."""
    from contextlib import aclosing

    folder, stem = weight_prefix(job_id).rsplit("/", 1)
    filename = f"{stem}_{saved_steps(training)}_steps_00001_.safetensors"
    item = dict(type="output", subfolder=folder, filename=filename)
    digest = hashlib.sha256()
    header = bytearray()
    size = 0
    limit = 8
    async with aclosing(client.stream_output(item)) as chunks:
        async for chunk in chunks:
            size += len(chunk)
            if size > 256 * 1024**2:
                raise ValueError("LoRA weight size exceeds limit")
            digest.update(chunk)
            if len(header) < 8:
                take = min(8 - len(header), len(chunk))
                header.extend(chunk[:take])
                chunk = chunk[take:]
                if len(header) == 8:
                    limit = 8 + int.from_bytes(header, "little")
                    if not 10 < limit <= 8 + 8 * 1024**2:
                        raise ValueError("Invalid LoRA header length")
            if len(header) >= 8 and len(header) < limit:
                header.extend(chunk[: limit - len(header)])
    if len(header) != limit or size <= limit:
        raise ValueError("Truncated LoRA weights")
    pairs = verify_header(header[8:], size - limit, training["rank"])
    return {
        "output": folder + "/" + filename,
        "sha256": digest.hexdigest(),
        "bytes": size,
        "pairs": pairs,
        "rank": training["rank"],
        "steps": training["steps"],
    }
