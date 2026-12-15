"""Fixed output topology and bounded native music output validation."""

import hashlib
import io
import json
import math
import re
import struct
import wave

import av

from .declared_comfy import widget
from .music_score import validate_abc_text
from .yue2_native_graph import build_native_yue2_fragment

MAX_BYTES = 64 * 1024**2
MAX_WAV_BYTES = 25 * 1024**2
PORTS = {
    "CheckpointLoaderSimple": ["MODEL", "CLIP", "VAE"],
    "YuE2GenerateABC": ["STRING"],
    "YuE2GenerateMusic": ["CONDITIONING", "FLOAT"],
    "EmptyYuE2LatentAudio": ["LATENT"],
    "ConditioningZeroOut": ["CONDITIONING"],
    "KSampler": ["LATENT"],
    "VAEDecodeAudio": ["AUDIO"],
    "SaveAudio": ["AUDIO"],
    "PreviewAny": ["STRING"],
}


def build_native_music_prompt(recipe, config, job_id):
    if not re.fullmatch(r"[a-f0-9]{32}", job_id) or recipe.profile_digest != config.digest:
        raise ValueError("Native Music profile identity changed")
    compose = recipe.template == "music-compose"
    fragment = build_native_yue2_fragment(
        recipe.parameters,
        checkpoint=config.checkpoint,
        policy=config.policy,
        operation="compose" if compose else "generate",
    )
    graph = fragment.graph
    if compose or recipe.parameters.score_source != "off":
        graph["9"] = {
            "class_type": "PreviewAny",
            "inputs": {
                "source": list(fragment.abc) if isinstance(fragment.abc, tuple) else fragment.abc
            },
        }
    if not compose:
        graph["8"] = {
            "class_type": "SaveAudio",
            "inputs": {"audio": list(fragment.audio), "filename_prefix": "flamoris/" + job_id},
        }
        graph["10"] = {"class_type": "PreviewAny", "inputs": {"source": ["3", 1]}}
    return graph


def node_manifest(specs):
    return (
        "sha256:"
        + hashlib.sha256(
            json.dumps(specs, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()
    )


def validate_native_music_nodes(specs, prompt):
    classes = {node["class_type"] for node in prompt.values()}
    if set(specs) != classes:
        raise ValueError("Native Music nodes are missing")
    for node in prompt.values():
        cls = node["class_type"]
        spec = specs[cls]
        if spec.get("output") != PORTS[cls] or spec.get("output_node", False) is not (
            cls in {"PreviewAny", "SaveAudio"}
        ):
            raise ValueError("Native Music output interface changed")
        fields = {
            **spec.get("input", {}).get("required", {}),
            **spec.get("input", {}).get("optional", {}),
        }
        if set(spec.get("input", {}).get("required", {})) - set(node["inputs"]) or set(
            node["inputs"]
        ) - set(fields):
            raise ValueError("Native Music input interface changed")
        for name, value in node["inputs"].items():
            definition = fields[name]
            if isinstance(value, list):
                source, port = value
                if (
                    type(port) is not int
                    or port < 0
                    or port >= len(PORTS[prompt[source]["class_type"]])
                ):
                    raise ValueError("Native Music port changed")
                actual = PORTS[prompt[source]["class_type"]][port]
                if definition[0] not in {actual, "*"}:
                    raise ValueError("Native Music link type changed")
            elif cls == "PreviewAny":
                if definition[0] != "*" or type(value) is not str:
                    raise ValueError("Native Music score preview changed")
            else:
                widget(value, definition, where=f"{cls}.{name}")


def completed_outputs(item, recipe, job_id):
    """Read only fixed output nodes; arbitrary text/paths are never published."""
    compose = recipe.template == "music-compose"
    scored = compose or recipe.parameters.score_source != "off"
    expected = {"9"} if compose else {"8", "10"} | ({"9"} if scored else set())
    outputs = item.get("outputs")
    if type(outputs) is not dict or set(outputs) != expected:
        raise ValueError("Native Music output nodes do not match request")

    def text(node):
        raw = outputs[node]
        if (
            type(raw) is not dict
            or set(raw) != {"text"}
            or type(raw["text"]) is not list
            or len(raw["text"]) != 1
            or type(raw["text"][0]) is not str
        ):
            raise ValueError("Native Music preview is invalid")
        return raw["text"][0]

    score = text("9") if scored else ""
    if scored:
        validate_abc_text(score)
        if recipe.parameters.score_source == "provided" and score != recipe.parameters.abc:
            raise ValueError("Native Music edited score changed")
    if compose:
        return score, None, None
    duration = text("10")
    if len(duration) > 32 or re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", duration) is None:
        raise ValueError("Native Music duration preview is invalid")
    seconds = float(duration)
    if (
        not math.isfinite(seconds)
        or not 0.04 <= seconds <= recipe.parameters.semantic.max_duration + 0.04
    ):
        raise ValueError("Native Music duration exceeds budget")
    node = outputs["8"]
    if (
        type(node) is not dict
        or set(node) != {"audio"}
        or type(node["audio"]) is not list
        or len(node["audio"]) != 1
    ):
        raise ValueError("Native Music requires one audio output")
    audio = node["audio"][0]
    if (
        type(audio) is not dict
        or set(audio) != {"filename", "subfolder", "type"}
        or audio.get("type") != "output"
        or audio.get("subfolder") != "flamoris"
        or type(audio.get("filename")) is not str
        or not re.fullmatch(re.escape(job_id) + r"_[0-9]+\.flac", audio["filename"])
    ):
        raise ValueError("Native Music audio is outside owned namespace")
    return score, seconds, audio


def validate_music_wav(data, seconds):
    """Only the reviewed single-track stereo/48kHz PCM16 domain is published."""
    if (
        not 44 <= len(data) <= MAX_WAV_BYTES
        or data[:4] != b"RIFF"
        or data[8:12] != b"WAVE"
        or struct.unpack_from("<I", data, 4)[0] + 8 != len(data)
    ):
        raise ValueError("Invalid music WAV")
    offset, fmt, audio, chunks = 12, None, None, 0
    while offset < len(data):
        if offset + 8 > len(data) or chunks >= 16:
            raise ValueError("Invalid music WAV chunks")
        kind = data[offset : offset + 4]
        size = struct.unpack_from("<I", data, offset + 4)[0]
        start, end = offset + 8, offset + 8 + size
        if end > len(data):
            raise ValueError("Invalid music WAV chunk length")
        if kind == b"fmt ":
            if fmt is not None or size != 16:
                raise ValueError("Invalid music WAV format")
            fmt = struct.unpack_from("<HHIIHH", data, start)
        elif kind == b"data":
            if audio is not None:
                raise ValueError("Duplicate music WAV audio")
            audio = size
        else:
            raise ValueError("Unsupported music WAV chunk")
        chunks += 1
        offset = end + (size & 1)
    if offset != len(data) or fmt != (1, 2, 48000, 192000, 4, 16):
        raise ValueError("Unsupported music WAV domain")
    if audio is None or audio % 4 or not 1 <= audio // 4 <= math.ceil((seconds + 1) * 48000):
        raise ValueError("Invalid music WAV duration")
    return {"sample_rate": 48000, "channels": 2, "frames": audio // 4}


def decode_native_music_flac(data, seconds):
    if type(data) is not bytes or not 0 < len(data) <= MAX_BYTES or data[:4] != b"fLaC":
        raise ValueError("Invalid native Music FLAC")
    result = io.BytesIO()
    count = 0
    try:
        with (
            av.open(io.BytesIO(data), mode="r", format="flac") as container,
            wave.open(result, "wb") as wav,
        ):
            wav.setnchannels(2)
            wav.setsampwidth(2)
            wav.setframerate(48000)
            streams = list(container.streams)
            if (
                len(streams) != 1
                or streams[0].type != "audio"
                or streams[0].codec_context.sample_rate != 48000
                or streams[0].codec_context.channels != 2
            ):
                raise ValueError("Native Music requires stereo 48 kHz")
            wav.setnchannels(2)
            wav.setsampwidth(2)
            wav.setframerate(48000)
            resampler = av.AudioResampler(format="s16", layout="stereo", rate=48000)
            for frame in container.decode(streams[0]):
                if frame.sample_rate != 48000 or len(frame.layout.channels) != 2:
                    raise ValueError("Native Music audio format changed")
                for converted in resampler.resample(frame):
                    count += converted.samples
                    if count > math.ceil((seconds + 0.04) * 48000) or count * 4 + 44 > MAX_BYTES:
                        raise ValueError("Native Music decoded audio exceeds bounds")
                    wav.writeframesraw(bytes(converted.planes[0])[: converted.samples * 4])
            for converted in resampler.resample(None):
                count += converted.samples
                if count > math.ceil((seconds + 0.04) * 48000) or count * 4 + 44 > MAX_BYTES:
                    raise ValueError("Native Music decoded audio exceeds bounds")
                wav.writeframesraw(bytes(converted.planes[0])[: converted.samples * 4])
    except av.error.FFmpegError:
        raise ValueError("Native Music FLAC cannot be decoded") from None
    data = result.getvalue()
    validate_music_wav(data, seconds)
    if abs(count / 48000 - seconds) > 0.04:
        raise ValueError("Native Music waveform duration changed")
    return data
