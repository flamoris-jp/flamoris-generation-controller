"""Synthetic LTX semantic fixtures, not production graphs."""

import pytest

from flamoris_generation_controller.video import parse_declaration, validate_video, video_profile


def fixture():
    def node(cls, **inputs):
        return {"class_type": cls, "inputs": inputs}

    graph = {
        "1": node("LoadImage", image="$start_image"),
        "2": node(
            "LTXVImgToVideo", image=["1", 0], positive=["3", 0],
            negative=["3", 1], vae=["14", 2], width=64, height=64,
            length=81, batch_size=1, strength=1.0,
        ),
        "3": node("LTXVConditioning", positive=["12", 0], negative=["13", 0], frame_rate=24),
        "4": node("RandomNoise", noise_seed=42),
        "5": node("CFGGuider", model=["14", 0], positive=["2", 0], negative=["2", 1], cfg=1.0),
        "6": node("KSamplerSelect", sampler_name="euler"),
        "7": node("ManualSigmas", sigmas="1, 0.5, 0"),
        "8": node(
            "SamplerCustomAdvanced", noise=["4", 0], guider=["5", 0],
            sampler=["6", 0], sigmas=["7", 0], latent_image=["2", 2],
        ),
        "9": node("VAEDecode", samples=["8", 0], vae=["14", 2]),
        "10": node("CreateVideo", images=["9", 0], fps=24),
        "11": node("SaveVideo", video=["10", 0], format="mp4", codec="h264"),
        "12": node("CLIPTextEncode", clip=["14", 1], text="synthetic positive"),
        "13": node("CLIPTextEncode", clip=["14", 1], text="synthetic negative"),
        "14": node("CheckpointLoaderSimple", ckpt_name="fixture.safetensors"),
    }

    def integer(label, default, minimum, maximum, *targets):
        return {
            "type": "integer", "role": "parameter", "label": label,
            "default": default, "minimum": minimum, "maximum": maximum,
            "targets": [{"node": n, "input": k} for n, k in targets],
        }

    declaration = {
        "version": 4,
        "video": {"mode": "i2v", "conditioning_node": "2"},
        "output": {"node": "11"},
        "parameters": {
            "start_image": {
                "type": "string", "role": "managed_input", "label": "Start",
                "required": True, "targets": [{"node": "1", "input": "image"}],
            },
            "width": integer("width", 64, 64, 1024, ("2", "width")),
            "height": integer("height", 64, 64, 1024, ("2", "height")),
            "frames": integer("frames", 81, 9, 161, ("2", "length")),
            "fps": integer("fps", 24, 1, 32, ("10", "fps"), ("3", "frame_rate")),
        },
    }
    return graph, declaration


def test_ltx_semantic_profile():
    graph, raw = fixture()
    decl = parse_declaration(raw)
    assert video_profile(decl) == "ltx-video-v1"
    validate_video(graph, decl)


@pytest.mark.parametrize(
    ("node", "key", "value"),
    [
        ("2", "width", 80),
        ("2", "length", 85),
        ("2", "batch_size", 2),
        ("3", "frame_rate", 16),
        ("7", "sigmas", "1, 0.5, 0.6, 0"),
        ("7", "sigmas", "1, " + ", ".join(["0.5"] * 51) + ", 0"),
        ("8", "latent_image", ["2", 0]),
        ("9", "vae", ["14", 1]),
        ("10", "audio", ["1", 0]),
    ],
)
def test_ltx_rejects_invalid_semantics(node, key, value):
    graph, raw = fixture()
    graph[node]["inputs"][key] = value
    with pytest.raises(ValueError):
        validate_video(graph, parse_declaration(raw))


def test_ltx_requires_both_fps_bindings():
    graph, raw = fixture()
    raw["parameters"]["fps"]["targets"].pop()
    with pytest.raises(ValueError):
        validate_video(graph, parse_declaration(raw))
