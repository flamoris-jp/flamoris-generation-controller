"""Synthetic LTX semantic fixtures, not production graphs."""

import pytest

from flamoris_generation_controller.models import ModelCatalog
from flamoris_generation_controller.video import parse_declaration, validate_video, video_profile
from flamoris_generation_controller.workflows import WorkflowStore


def fixture():
    def node(cls, **inputs):
        return {"class_type": cls, "inputs": inputs}

    graph = {
        "1": node("LoadImage", image="$start_image"),
        "2": node(
            "LTXVImgToVideo",
            image=["1", 0],
            positive=["3", 0],
            negative=["3", 1],
            vae=["14", 2],
            width=64,
            height=64,
            length=81,
            batch_size=1,
            strength=1.0,
        ),
        "3": node("LTXVConditioning", positive=["12", 0], negative=["13", 0], frame_rate=24),
        "4": node("RandomNoise", noise_seed=42),
        "5": node("CFGGuider", model=["14", 0], positive=["2", 0], negative=["2", 1], cfg=1.0),
        "6": node("KSamplerSelect", sampler_name="euler"),
        "7": node("ManualSigmas", sigmas="1, 0.5, 0"),
        "8": node(
            "SamplerCustomAdvanced",
            noise=["4", 0],
            guider=["5", 0],
            sampler=["6", 0],
            sigmas=["7", 0],
            latent_image=["2", 2],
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
            "type": "integer",
            "role": "parameter",
            "label": label,
            "default": default,
            "minimum": minimum,
            "maximum": maximum,
            "targets": [{"node": n, "input": k} for n, k in targets],
        }

    declaration = {
        "version": 4,
        "video": {"mode": "i2v", "conditioning_node": "2"},
        "output": {"node": "11"},
        "parameters": {
            "start_image": {
                "type": "string",
                "role": "managed_input",
                "label": "Start",
                "required": True,
                "targets": [{"node": "1", "input": "image"}],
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


def test_ltx_registration_build_and_restart(settings):
    graph, raw = fixture()
    graph["11"]["inputs"]["filename_prefix"] = "flamoris"
    raw["parameters"]["model"] = {
        "type": "string",
        "role": "model",
        "label": "Checkpoint",
        "model_kind": "checkpoint",
        "default": "fixture.safetensors",
        "enum": ["fixture.safetensors"],
        "targets": [{"node": "14", "input": "ckpt_name"}],
    }
    covered = {
        (target["node"], target["input"])
        for spec in raw["parameters"].values()
        for target in spec["targets"]
    }
    covered.add(("11", "filename_prefix"))
    raw["constants"] = [
        {"node": key, "input": field}
        for key, node in graph.items()
        for field, value in node["inputs"].items()
        if type(value) is not list and (key, field) not in covered
    ]
    outputs = {
        "LoadImage": ["IMAGE"],
        "LTXVImgToVideo": ["CONDITIONING", "CONDITIONING", "LATENT"],
        "LTXVConditioning": ["CONDITIONING", "CONDITIONING"],
        "RandomNoise": ["NOISE"],
        "CFGGuider": ["GUIDER"],
        "KSamplerSelect": ["SAMPLER"],
        "ManualSigmas": ["SIGMAS"],
        "SamplerCustomAdvanced": ["LATENT", "LATENT"],
        "VAEDecode": ["IMAGE"],
        "CreateVideo": ["VIDEO"],
        "SaveVideo": [],
        "CLIPTextEncode": ["CONDITIONING"],
        "CheckpointLoaderSimple": ["MODEL", "CLIP", "VAE"],
    }
    # Synthetic installed-node metadata, not an export from an actual runtime.
    info = {}
    for node in graph.values():
        cls = node["class_type"]
        fields = {}
        for name, value in node["inputs"].items():
            if type(value) is list:
                source = graph[value[0]]["class_type"]
                fields[name] = [outputs[source][value[1]]]
            elif name in {"fps", "frame_rate", "cfg", "strength"}:
                fields[name] = ["FLOAT"]
            elif type(value) is int:
                fields[name] = ["INT"]
            else:
                fields[name] = ["STRING"]
        info[cls] = {
            "input": {"required": fields},
            "output": outputs[cls],
            "output_node": cls == "SaveVideo",
        }
    path = settings.model_root / "checkpoints" / "fixture.safetensors"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"synthetic placeholder")
    catalog = ModelCatalog(settings)
    store = WorkflowStore(catalog, settings.workflow_dir, declared_comfy_nodes=list(info))
    definition = store.definitions.register(
        "Synthetic LTX I2V", graph, declaration=raw, node_specs=info
    )
    assert definition["video"]["profile"] == "ltx-video-v1"
    built = store.build(
        definition["id"], {"start_image": "a" * 32, "fps": 16, "frames": 49}
    )
    assert built["prompt"]["3"]["inputs"]["frame_rate"] == 16
    assert built["prompt"]["10"]["inputs"]["fps"] == 16
    store.save(built["workflow_id"])
    fresh = WorkflowStore(catalog, settings.workflow_dir, declared_comfy_nodes=list(info))
    assert fresh.prompt(fresh.get(built["workflow_id"])) == built["prompt"]
    with pytest.raises(ValueError):
        store.build(definition["id"], {"start_image": "a" * 32, "frames": 85})
