"""Bounded single-image upscale checks, not another execution or job authority."""

import hashlib
import io
import re

from PIL import Image

from .image_decode import decode_image

CLASSES = {"LoadImage", "UpscaleModelLoader", "ImageUpscaleWithModel", "ImageScale", "SaveImage"}
TRIGGERS = {"UpscaleModelLoader", "ImageUpscaleWithModel"}
OUTPUT_BYTES = 64 * 1024**2


def contract(graph, declaration):
    """Recognize by node interface and bindings; never by model name or node number."""
    classes = [node["class_type"] for node in graph.values()]
    if not TRIGGERS.intersection(classes):
        return None
    if declaration.version != 1 or len(classes) != 5 or set(classes) != CLASSES:
        raise ValueError("Upscale requires the bounded five-node single-image graph")
    ids = {node["class_type"]: key for key, node in graph.items()}
    load, model, upscale, resize, save = (
        ids[k]
        for k in (
            "LoadImage",
            "UpscaleModelLoader",
            "ImageUpscaleWithModel",
            "ImageScale",
            "SaveImage",
        )
    )
    if (
        graph[upscale]["inputs"] != {"upscale_model": [model, 0], "image": [load, 0]}
        or graph[resize]["inputs"]["image"] != [upscale, 0]
        or graph[save]["inputs"]["images"] != [resize, 0]
        or declaration.output.node != save
        or graph[resize]["inputs"]["upscale_method"] != "lanczos"
        or graph[resize]["inputs"]["crop"] != "disabled"
    ):
        raise ValueError("Unsupported upscale connections or resize method")
    bindings = {}
    required = {
        (load, "image"): "managed_input",
        (model, "model_name"): "model",
        (resize, "width"): "parameter",
        (resize, "height"): "parameter",
    }
    for name, spec in declaration.parameters.items():
        destinations = [(target.node, target.input) for target in spec.targets]
        if len(destinations) != 1 or required.get(destinations[0]) != spec.role:
            raise ValueError("Upscale requires exactly its four typed parameter bindings")
        bindings[destinations[0]] = name
    if set(bindings) != set(required) or len(declaration.parameters) != 4:
        raise ValueError("Missing upscale parameter binding")
    model_spec = declaration.parameters[bindings[(model, "model_name")]]
    if model_spec.model_kind != "upscale_model" or not model_spec.enum:
        raise ValueError("Upscale loader requires a catalog model binding and explicit choices")
    if {(t.node, t.input) for t in declaration.constants} != {
        (resize, "upscale_method"),
        (resize, "crop"),
    }:
        raise ValueError("Upscale constants must fix method and crop")
    for dimension in ("width", "height"):
        spec = declaration.parameters[bindings[(resize, dimension)]]
        if (
            spec.type != "integer"
            or spec.minimum is None
            or spec.minimum < 64
            or spec.maximum is None
            or spec.maximum > 4096
        ):
            raise ValueError("Upscale dimensions require explicit bounded integer declarations")
        value = graph[resize]["inputs"][dimension]
        if type(value) is not int or not 64 <= value <= 4096:
            raise ValueError("Upscale dimensions exceed their contract")
    return {
        "source_role": bindings[(load, "image")],
        "model_role": bindings[(model, "model_name")],
        "width_role": bindings[(resize, "width")],
        "height_role": bindings[(resize, "height")],
        "width": graph[resize]["inputs"]["width"],
        "height": graph[resize]["inputs"]["height"],
        "model_name": graph[model]["inputs"]["model_name"],
        "output_node": save,
    }


def approved_models(graph, declaration, catalog, *, all_choices=False):
    found = contract(graph, declaration)
    if found is None:
        return None
    names = (
        declaration.parameters[found["model_role"]].enum if all_choices else [found["model_name"]]
    )
    for name in names:
        catalog.approve_upscale(name)
    return found


def input_dimensions(data, mime_type, expected):
    dimensions = decode_image(data, mime_type, max_dimension=1024, max_pixels=1024**2)
    if len(data) > 8 * 1024**2:
        raise ValueError("Upscale input exceeds 8 MiB")
    with Image.open(io.BytesIO(data)) as image:
        if image.mode != "RGB" or "transparency" in image.info or image.getexif().get(274, 1) != 1:
            raise ValueError("Upscale input requires opaque 8-bit RGB without EXIF rotation")
    w, h = dimensions["width"], dimensions["height"]
    width, height = expected["width"], expected["height"]
    if (
        min(w, h) < 64
        or not w < width <= 4 * w
        or not h < height <= 4 * h
        or width * h != height * w
        or (4 * w) * (4 * h) > 4096**2
    ):
        raise ValueError("Upscale input, native intermediate or aspect ratio exceeds contract")
    return dimensions


def output_item(raw, expected, job_id):
    outputs = [
        item for item in raw.get("outputs", []) if item.get("node_id") == expected["output_node"]
    ]
    if len(outputs) != 1:
        raise ValueError("Upscale requires exactly one declared output")
    item = outputs[0]
    if (
        item.get("type") != "output"
        or item.get("subfolder") != "flamoris"
        or re.fullmatch(re.escape(job_id) + r"_[0-9]+_\.png", item.get("filename", "")) is None
    ):
        raise ValueError("Upscale output is outside the owned PNG prefix")
    return item


def verified_image(data, expected):
    dimensions = decode_image(bytes(data), "image/png")
    if dimensions != {"width": expected["width"], "height": expected["height"]}:
        raise ValueError("Upscale output does not match requested dimensions")
    with Image.open(io.BytesIO(data)) as image:
        if image.mode != "RGB":
            raise ValueError("Upscale output requires RGB PNG")
    return {**dimensions, "size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
