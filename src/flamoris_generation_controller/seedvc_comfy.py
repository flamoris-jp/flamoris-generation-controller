"""Exact SeedVCRun audio graph; not an arbitrary audio graph registration API."""

import io
import re
import wave

import av

from .declared_comfy import widget
from .seedvc import MAX_OUTPUT_BYTES, REQUIRED_NODES, validate_seedvc_output


def build_seedvc_prompt(p, job_id):
    if not re.fullmatch(r"[a-f0-9]{32}", job_id):
        raise ValueError("Invalid SeedVC job identity")
    return {
        "1": {"class_type": "LoadAudio", "inputs": {"audio": "$source_audio"}},
        "2": {"class_type": "LoadAudio", "inputs": {"audio": "$reference_audio"}},
        "3": {
            "class_type": "SeedVCRun",
            "inputs": {
                "source_audio": ["1", 0],
                "ref_audio": ["2", 0],
                "steps": p.diffusion_steps,
                "speed": p.length_adjust,
                "inference_cfg_rate": p.inference_cfg_rate,
                "f0_condition": p.mode == "singing",
                "auto_f0_adjust": p.auto_f0_adjust,
                "pitch_shift": p.semi_tone_shift,
                "unload_model": True,
            },
        },
        "4": {
            "class_type": "SaveAudio",
            "inputs": {"audio": ["3", 0], "filename_prefix": "flamoris/" + job_id},
        },
    }


def validate_seedvc_nodes(specs, prompt):
    """Check the live node interfaces, while keeping filenames controller-owned."""
    if set(specs) != REQUIRED_NODES:
        raise ValueError("SeedVC node set is not installed")
    for node in prompt.values():
        cls = node["class_type"]
        spec = specs[cls]
        fields = spec.get("input", {}).get("required", {})
        if (
            set(fields) != set(node["inputs"])
            or spec.get("input", {}).get("optional")
            or spec.get("output") != ["AUDIO"]
            or spec.get("output_node", False) is not (cls == "SaveAudio")
        ):
            raise ValueError("SeedVC node interface changed")
        for name, value in node["inputs"].items():
            definition = fields[name]
            if not isinstance(definition, list) or not 1 <= len(definition) <= 2:
                raise ValueError("SeedVC node input interface changed")
            if isinstance(value, list):
                if definition[0] != "AUDIO":
                    raise ValueError("SeedVC audio connection type changed")
            elif cls == "LoadAudio":
                if not isinstance(definition[0], list) and definition[0] != "COMBO":
                    raise ValueError("SeedVC LoadAudio interface changed")
            else:
                widget(value, definition, where=f"{cls}.{name}")


def seedvc_output_item(raw, job_id):
    outputs = raw.get("outputs", [])
    if len(outputs) != 1:
        raise ValueError("SeedVC requires exactly one saved FLAC")
    item = outputs[0]
    if (
        item.get("node_id") != "4"
        or item.get("type") != "output"
        or item.get("subfolder") != "flamoris"
        or not re.fullmatch(re.escape(job_id) + r"_[0-9]+\.flac", item.get("filename", ""))
    ):
        raise ValueError("SeedVC output is outside its declared job namespace")
    return item


def decode_seedvc_flac(data, params, source_seconds):
    """Decode a bounded native FLAC into mono PCM16 WAV without changing rate."""
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_OUTPUT_BYTES:
        raise ValueError("SeedVC FLAC exceeds byte limit")
    if data[:4] != b"fLaC":
        raise ValueError("SeedVC output is not FLAC")
    result = io.BytesIO()
    rate = params.sample_rate
    samples = 0
    try:
        with (
            av.open(io.BytesIO(data), mode="r", format="flac") as container,
            wave.open(result, "wb") as wav,
        ):
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            streams = list(container.streams)
            if (
                len(streams) != 1
                or streams[0].type != "audio"
                or streams[0].codec_context.name != "flac"
                or streams[0].codec_context.sample_rate != rate
                or streams[0].codec_context.channels != 1
            ):
                raise ValueError("SeedVC FLAC stream does not match its profile")
            resampler = av.AudioResampler(format="s16", layout="mono", rate=rate)
            for frame in container.decode(streams[0]):
                if frame.sample_rate != rate or len(frame.layout.channels) != 1:
                    raise ValueError("SeedVC FLAC decoded format changed")
                for converted in resampler.resample(frame):
                    samples += converted.samples
                    if samples > rate * 40:
                        raise ValueError("SeedVC output exceeds duration limit")
                    wav.writeframesraw(bytes(converted.planes[0])[: converted.samples * 2])
            for converted in resampler.resample(None):
                samples += converted.samples
                if samples > rate * 40:
                    raise ValueError("SeedVC output exceeds duration limit")
                wav.writeframesraw(bytes(converted.planes[0])[: converted.samples * 2])
    except av.error.FFmpegError:
        raise ValueError("SeedVC FLAC could not be decoded") from None
    output = result.getvalue()
    validate_seedvc_output(output, params, source_seconds)
    return output
