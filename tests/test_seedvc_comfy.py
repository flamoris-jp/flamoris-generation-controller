"""Synthetic node metadata and FLAC tests for the fixed SeedVC ComfyUI graph."""

import io
from fractions import Fraction

import av
import pytest
from test_seedvc import params

from flamoris_generation_controller.seedvc import validate_seedvc_output
from flamoris_generation_controller.seedvc_comfy import (
    build_seedvc_prompt,
    decode_seedvc_flac,
    seedvc_output_item,
    validate_seedvc_nodes,
)


def specs():
    return {
        "LoadAudio": {
            "input": {"required": {"audio": [["test.wav"]]}},
            "output": ["AUDIO"],
        },
        "SeedVCRun": {
            "input": {
                "required": {
                    "source_audio": ["AUDIO"],
                    "ref_audio": ["AUDIO"],
                    "steps": ["INT", {"min": 1, "max": 200}],
                    "speed": ["FLOAT", {"min": 0.5, "max": 2.0}],
                    "inference_cfg_rate": ["FLOAT", {"min": 0, "max": 1}],
                    "f0_condition": ["BOOLEAN"],
                    "auto_f0_adjust": ["BOOLEAN"],
                    "pitch_shift": ["INT", {"min": -24, "max": 24}],
                    "unload_model": ["BOOLEAN"],
                },
            },
            "output": ["AUDIO"],
        },
        "SaveAudio": {
            "input": {"required": {"audio": ["AUDIO"], "filename_prefix": ["STRING"]}},
            "output": ["AUDIO"],
            "output_node": True,
        },
    }


def flac(rate=44100):
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="flac") as container:
        stream = container.add_stream("flac", rate=rate, layout="mono")
        for offset in range(0, rate * 2, 1024):
            frame = av.AudioFrame(
                format="s16", layout="mono", samples=min(1024, rate * 2 - offset)
            )
            frame.sample_rate = rate
            frame.pts = offset
            frame.time_base = Fraction(1, rate)
            for plane in frame.planes:
                plane.update(bytes(plane.buffer_size))
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
    return buffer.getvalue()


def test_fixed_graph_and_live_schema():
    p = params(mode="singing")
    prompt = build_seedvc_prompt(p, "a" * 32)
    validate_seedvc_nodes(specs(), prompt)
    assert prompt["3"]["inputs"]["f0_condition"] is True
    assert prompt["3"]["inputs"]["auto_f0_adjust"] is False
    assert prompt["3"]["inputs"]["unload_model"] is True
    wrong = specs()
    wrong["SeedVCRun"]["input"]["required"]["ref_audio"] = ["IMAGE"]
    with pytest.raises(ValueError):
        validate_seedvc_nodes(wrong, prompt)


def test_flac_conversion_and_scope():
    p = params(mode="singing")
    wav = decode_seedvc_flac(flac(), p, 2)
    assert validate_seedvc_output(wav, p, 2)["sample_rate"] == 44100
    with pytest.raises(ValueError):
        decode_seedvc_flac(flac(rate=22050), p, 2)
    job = "a" * 32
    item = {"node_id": "4", "type": "output", "subfolder": "flamoris",
            "filename": job + "_00001.flac"}
    assert seedvc_output_item({"outputs": [item]}, job) == item
    with pytest.raises(ValueError):
        seedvc_output_item({"outputs": [{**item, "subfolder": "other"}]}, job)
