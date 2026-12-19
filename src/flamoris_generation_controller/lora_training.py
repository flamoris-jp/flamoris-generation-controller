"""One bounded, opt-in sheet training graph. No filesystem or queue authority."""

import hashlib
import json
import math
import re

from pydantic import Field

from .declared_comfy import Strict
from .models import model_name

PROFILE = {"profile": "lora-sheet-v1"}
TRAINING = {"TrainLoraNode", "SaveLoRA"}


class Crop(Strict):
    source: int = Field(default=1, ge=1, le=4)
    x: int = Field(ge=0, le=4095)
    y: int = Field(ge=0, le=4095)
    side: int = Field(ge=32, le=2048)
    caption: str = Field(min_length=1, max_length=512)


class Sheet(Strict):
    checkpoint: str = Field(min_length=1, max_length=256)
    crops: list[Crop] = Field(min_length=1, max_length=12)
    preview: str = Field(min_length=1, max_length=512)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    steps: int = Field(default=96, ge=1, le=256)
    rank: int = Field(default=2, ge=1, le=4)


def compile_sheet(data):
    s = Sheet.model_validate(data)
    model_name(s.checkpoint)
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
        role = "sheet" if index == 1 else f"sheet{index}"
        sheets[index] = add(index + 1, "LoadImage", image="$" + role)
        bindings[role] = {
            "type": "string",
            "role": "managed_input",
            "label": "Training sheet" if index == 1 else f"Training sheet {index}",
            "required": True,
            "targets": [{"node": str(index + 1), "input": "image"}],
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
            width=256,
            height=256,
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
        existing_lora="[None]",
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

        crops = [
            dict(
                source=int(inputs(n)["image"][0]) - 1,
                x=inputs(n)["x"],
                y=inputs(n)["y"],
                side=inputs(n)["width"],
                caption=inputs(n + 3)["text"],
            )
            for n in range(100, 220, 10)
            if str(n) in graph
        ]
        expected, schema = compile_sheet(
            dict(
                checkpoint=inputs(1)["ckpt_name"],
                crops=crops,
                preview=inputs(12)["text"],
                **{k: inputs(7)[k] for k in ("seed", "rank", "steps")},
            )
        )
        parameters = schema["parameters"]
        if (
            decl.version == 1
            and decl.output.node == "18"
            and set(decl.parameters) == set(parameters)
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


def check_dimensions(prompt, dimensions, source):
    for node in prompt.values():
        if node["class_type"] == "ImageCrop":
            c = node["inputs"]
            if c["image"] != [source, 0]:
                continue
            if (
                c["x"] + c["width"] > dimensions["width"]
                or c["y"] + c["height"] > dimensions["height"]
            ):
                raise ValueError("Training crop outside sheet")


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
    filename = f"{stem}_{training['steps']}_steps_00001_.safetensors"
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
