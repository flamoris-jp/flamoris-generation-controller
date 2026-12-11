"""Initial bounded LTX I2V profile for installed, reviewed API graphs."""

import re


def validate_ltx_video(graph, decl):
    """One native silent I2V path; generic validation checks installed node policy."""

    def one(cls):
        items = [(key, n["inputs"]) for key, n in graph.items() if n["class_type"] == cls]
        if len(items) != 1:
            raise ValueError(f"LTX requires exactly one {cls}")
        return items[0]

    classes = [n["class_type"] for n in graph.values()]
    allowed = {
        "CheckpointLoaderSimple",
        "UNETLoader",
        "CLIPLoader",
        "VAELoader",
        "CLIPTextEncode",
        "LoadImage",
        "LTXVImgToVideo",
        "LTXVConditioning",
        "ModelSamplingLTXV",
        "RandomNoise",
        "CFGGuider",
        "KSamplerSelect",
        "ManualSigmas",
        "SamplerCustomAdvanced",
        "VAEDecode",
        "CreateVideo",
        "SaveVideo",
    }
    if set(classes) - allowed or any(
        classes.count(cls) > (2 if cls == "CLIPTextEncode" else 1) for cls in set(classes)
    ):
        raise ValueError("Unsupported LTX node classes or counts")
    cond_id, cond = one("LTXVImgToVideo")
    rate_id, rate = one("LTXVConditioning")
    load_id, _ = one("LoadImage")
    noise_id, _ = one("RandomNoise")
    guide_id, guide = one("CFGGuider")
    sampler_id, _ = one("KSamplerSelect")
    sigma_id, sigma = one("ManualSigmas")
    sample_id, sample = one("SamplerCustomAdvanced")
    decode_id, decode = one("VAEDecode")
    creator_id, creator = one("CreateVideo")
    save_id, save = one("SaveVideo")
    if decl.video.mode != "i2v" or decl.video.conditioning_node != cond_id:
        raise ValueError("LTX requires the I2V conditioning node")
    roles = {key for key, value in decl.parameters.items() if value.role == "managed_input"}
    if roles != {"start_image"} or [
        t.model_dump() for t in decl.parameters["start_image"].targets
    ] != [{"node": load_id, "input": "image"}]:
        raise ValueError("LTX requires one managed start image")
    if cond.get("image") != [load_id, 0] or cond.get("batch_size") != 1:
        raise ValueError("LTX requires one directly conditioned sequence")

    def bindings(key, targets, lower, upper):
        spec = decl.parameters.get(key)
        if (
            spec is None
            or spec.role != "parameter"
            or spec.type != "integer"
            or {(t.node, t.input) for t in spec.targets} != targets
            or len(spec.targets) != len(targets)
            or spec.minimum is None
            or spec.minimum < lower
            or spec.maximum is None
            or spec.maximum > upper
        ):
            raise ValueError(f"LTX {key} requires bounded semantic bindings")

    bindings("width", {(cond_id, "width")}, 64, 1024)
    bindings("height", {(cond_id, "height")}, 64, 1024)
    bindings("frames", {(cond_id, "length")}, 9, 161)
    bindings("fps", {(creator_id, "fps"), (rate_id, "frame_rate")}, 1, 32)
    width, height, frames, fps = (
        cond.get("width"),
        cond.get("height"),
        cond.get("length"),
        creator.get("fps"),
    )
    if (
        any(type(v) is not int for v in (width, height, frames, fps))
        or not 64 <= width <= 1024
        or not 64 <= height <= 1024
        or width % 32
        or height % 32
        or width * height > 832 * 832
        or not 9 <= frames <= 161
        or frames % 8 != 1
        or not 1 <= fps <= 32
        or frames / fps > 10.1
        or rate.get("frame_rate") != fps
    ):
        raise ValueError("LTX dimensions, frame count or FPS exceed profile")

    upstream = (
        cond.get("positive") == [rate_id, 0]
        and cond.get("negative") == [rate_id, 1]
        and guide.get("positive") == [cond_id, 0]
        and guide.get("negative") == [cond_id, 1]
    )
    downstream = (
        rate.get("positive") == [cond_id, 0]
        and rate.get("negative") == [cond_id, 1]
        and guide.get("positive") == [rate_id, 0]
        and guide.get("negative") == [rate_id, 1]
    )
    if (
        not (upstream or downstream)
        or sample.get("latent_image") != [cond_id, 2]
        or sample.get("noise") != [noise_id, 0]
        or sample.get("guider") != [guide_id, 0]
        or sample.get("sampler") != [sampler_id, 0]
        or sample.get("sigmas") != [sigma_id, 0]
        or decode.get("samples") != [sample_id, 0]
        or decode.get("vae") != cond.get("vae")
        or creator.get("images") != [decode_id, 0]
        or "audio" in creator
        or decl.output.node != save_id
        or save.get("video") != [creator_id, 0]
        or save.get("format") != "mp4"
        or save.get("format.codec", save.get("codec")) != "h264"
    ):
        raise ValueError("LTX requires direct bounded sampling and silent MP4 output")

    raw = sigma.get("sigmas")
    if type(raw) is not str or len(raw) > 1024:
        raise ValueError("LTX sigma schedule must be bounded")
    parts = [part.strip() for part in raw.split(",")]
    if not 2 <= len(parts) <= 51 or any(
        re.fullmatch(r"(?:0|1)(?:\.[0-9]{1,12})?", part) is None for part in parts
    ):
        raise ValueError("LTX sigma schedule must contain 1–50 decimal steps")
    values = [float(part) for part in parts]
    if not (
        values[0] == 1
        and values[-1] == 0
        and all(0 <= b < a <= 1 for a, b in zip(values[:-1], values[1:], strict=True))
    ):
        raise ValueError("LTX sigma schedule must strictly decrease from 1 to 0")
