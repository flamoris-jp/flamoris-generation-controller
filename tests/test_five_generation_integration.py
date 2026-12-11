"""Five candidate families share one admission fence; no GPU/runtime is used."""

import httpx
import pytest
from test_ltx_video import fixture as ltx_fixture
from test_yue2_native_execution import NativeFake, fixture_contract

from flamoris_generation_controller.jobs import GenerationBusyError
from flamoris_generation_controller.postprocess_comfy import RIFE_NODES, SEED_NODES
from flamoris_generation_controller.providers.base import ProviderJob
from flamoris_generation_controller.runtime import GenerationController
from flamoris_generation_controller.seedvc import REQUIRED_NODES
from flamoris_generation_controller.yue2_native_comfy import PORTS


def register_ltx(controller):
    graph, raw = ltx_fixture()
    graph["14"]["inputs"]["ckpt_name"] = "base.safetensors"
    graph["11"]["inputs"]["filename_prefix"] = "flamoris"
    raw["parameters"]["model"] = {
        "type": "string",
        "role": "model",
        "label": "Checkpoint",
        "model_kind": "checkpoint",
        "default": "base.safetensors",
        "enum": ["base.safetensors"],
        "targets": [{"node": "14", "input": "ckpt_name"}],
    }
    covered = {
        (target["node"], target["input"])
        for spec in raw["parameters"].values()
        for target in spec["targets"]
    } | {("11", "filename_prefix")}
    raw["constants"] = [
        {"node": key, "input": field}
        for key, node in graph.items()
        for field, value in node["inputs"].items()
        if type(value) is not list and (key, field) not in covered
    ]
    outputs = {
        **PORTS,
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
    }
    specs = {}
    for node in graph.values():
        fields = {}
        for name, value in node["inputs"].items():
            fields[name] = (
                [outputs[graph[value[0]]["class_type"]][value[1]]]
                if type(value) is list
                else ["FLOAT"]
                if name in {"fps", "frame_rate", "cfg", "strength"}
                else ["INT"]
                if type(value) is int
                else ["STRING"]
            )
        specs[node["class_type"]] = {
            "input": {"required": fields},
            "output": outputs[node["class_type"]],
            "output_node": node["class_type"] == "SaveVideo",
        }
    definition = controller.workflows.definitions.register(
        "Synthetic LTX", graph, declaration=raw, node_specs=specs
    )
    return controller.workflows.build(definition["id"], {"start_image": "a" * 32})["workflow_id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("held", ["ltx", "seedvr2", "rife", "seedvc", "yue2"])
async def test_all_five_route_through_one_admission_authority(
    settings, tmp_path, monkeypatch, held
):
    _config, specs, settings = fixture_contract(settings, tmp_path)
    ltxnodes = {
        "LoadImage",
        "LTXVImgToVideo",
        "LTXVConditioning",
        "RandomNoise",
        "CFGGuider",
        "KSamplerSelect",
        "ManualSigmas",
        "SamplerCustomAdvanced",
        "VAEDecode",
        "CreateVideo",
        "SaveVideo",
        "CLIPTextEncode",
        "CheckpointLoaderSimple",
    }
    settings = settings.model_copy(
        update={
            "declared_comfy_nodes": sorted(
                set(settings.declared_comfy_nodes)
                | RIFE_NODES
                | SEED_NODES
                | REQUIRED_NODES
                | ltxnodes
            ),
            "rife_comfy_manifest": "sha256:" + "a" * 64,
            "seedvr2_comfy_manifest": "sha256:" + "b" * 64,
            "seedvc_comfy_manifest": "sha256:" + "c" * 64,
        }
    )
    fake = NativeFake(specs)
    c = GenerationController(settings, transport=httpx.MockTransport(fake.handle))
    try:
        workflows = {
            "ltx": register_ltx(c),
            "rife": c.workflows.build("video-interpolate", {"source_video": "a" * 32})[
                "workflow_id"
            ],
            "seedvr2": c.workflows.build(
                "video-upscale", {"source_video": "a" * 32, "width": 128, "height": 128}
            )["workflow_id"],
            "seedvc": c.workflows.build(
                "voice-convert", {"source_audio": "a" * 32, "reference_audio": "b" * 32}
            )["workflow_id"],
            "yue2": c.workflows.build("music-native-generate", {"style": "synthetic"})[
                "workflow_id"
            ],
        }
        calls = []

        async def accept(request, job_id):
            calls.append(request.operation)
            return ProviderJob("synthetic-owned-execution")

        # Only provider execution is faked. Actual recipe validation, routing,
        # durable reservation, busy rejection and facade authority remain real.
        for provider_id in ("comfyui", "comfyui-music"):
            monkeypatch.setattr(c.providers.get(provider_id), "submit", accept)
        await c.jobs.submit(workflows[held])
        for other in workflows.values():
            with pytest.raises(GenerationBusyError):
                await c.jobs.submit(other)
        assert len(calls) == 1
        assert c.jobs.activity()["busy"] is True
        routes = {
            item["id"] for item in c.capabilities.list({pid: True for pid in c.providers.ids()})
        }
        assert {
            "video.generate",
            "video.postprocess",
            "audio.voice.convert",
            "music.native.generate",
            "music.compose",
        } <= routes
    finally:
        await c.close()
