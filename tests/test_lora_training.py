"""Synthetic installed nodes and a fake ComfyUI. No model or GPU needed."""

import base64
import hashlib
import io
import json
from copy import deepcopy
from uuid import uuid4

import httpx
import pytest
from PIL import Image

from flamoris_generation_controller.config import Settings
from flamoris_generation_controller.contracts import CallerContext, ControllerError
from flamoris_generation_controller.declared_comfy import validate
from flamoris_generation_controller.lora_training import PROFILE, compile_sheet
from flamoris_generation_controller.providers.base import SubmissionRejected
from flamoris_generation_controller.runtime import GenerationController

DATA = {
    "checkpoint": "test.safetensors",
    "preview": "sample, smiling",
    "crops": [{"x": i * 32, "y": 0, "side": 32, "caption": f"sample {i}"} for i in range(7)],
}


def specs(graph):
    result = {}
    for node in graph.values():
        kind = node["class_type"]
        fields = {}
        for key, value in node["inputs"].items():
            if isinstance(value, list):
                fields[key] = ["LINK"]
            else:
                fields[key] = [
                    {int: "INT", str: "STRING", float: "FLOAT", bool: "BOOLEAN"}[type(value)]
                ]
        result[kind] = {
            "input": {"required": fields},
            "output": ["LINK"] * 3,
            "output_node": kind in {"SaveImage", "SaveLoRA"},
        }
    result["LoadImage"]["input"]["required"]["image"] = [["placeholder.png"]]
    result["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"] = [[DATA["checkpoint"]]]
    result["TrainLoraNode"]["output"] = ["LORA_MODEL", "LOSS_MAP", "INT"]
    result["SaveLoRA"]["input"]["required"].update(lora=["LORA_MODEL"], steps=["INT"])
    result["LoraModelLoader"]["input"]["required"]["lora"] = ["LORA_MODEL"]
    return result


@pytest.mark.parametrize(
    "key,value", [("steps", 257), ("rank", 5), ("crops", []), ("prefix", "custom")]
)
def test_bounds(key, value):
    with pytest.raises(ValueError):
        compile_sheet({**DATA, key: value})


def test_no_raw_override_or_unapproved_training():
    graph, decl = compile_sheet(DATA)
    info = specs(graph)
    with pytest.raises(ValueError, match="policy"):
        validate(graph, decl, info, set(info) - {"SaveLoRA"})
    for node, key, value in [
        ("8", "prefix", "other"),
        ("7", "steps", 999),
        ("7", "offloading", False),
    ]:
        graph, decl = compile_sheet(DATA)
        graph[node]["inputs"][key] = value
        with pytest.raises(ValueError, match="bounded"):
            validate(graph, decl, info, set(info))


@pytest.mark.parametrize("source", [0, 2, 5, True, "1"])
def test_invalid_or_gapped_source(source):
    with pytest.raises(ValueError):
        compile_sheet({**DATA, "crops": [dict(DATA["crops"][0], source=source)]})


def test_four_sheets():
    crops = [dict(DATA["crops"][0], source=1 + i % 4, caption=f"pose {i}") for i in range(12)]
    graph, decl = compile_sheet({**DATA, "crops": crops})
    info = specs(graph)
    validate(graph, decl, info, set(info))
    for i, crop in enumerate(crops):
        assert graph[str(100 + 10 * i)]["inputs"]["image"] == [str(crop["source"] + 1), 0]
        assert graph[str(103 + 10 * i)]["inputs"]["text"] == crop["caption"]
    decl["parameters"]["sheet3"]["targets"][0]["node"] = "2"
    with pytest.raises(ValueError):
        validate(graph, decl, info, set(info))


@pytest.mark.parametrize("multiple", [False, True])
@pytest.mark.parametrize("width", [223, 224])
async def test_mcp_training(tmp_path, width, multiple):
    info = specs(compile_sheet(DATA)[0])
    settings = Settings(
        model_root=tmp_path / "models",
        workflow_dir=tmp_path / "recipes",
        output_dir=tmp_path / "out",
        comfyui_input_root=tmp_path / "inputs",
        declared_comfy_nodes=list(info),
    )
    settings.comfyui_input_root.mkdir()
    root = settings.model_root / "checkpoints"
    root.mkdir(parents=True)
    (root / DATA["checkpoint"]).write_bytes(b"fake")
    posts = []

    def handle(request):
        path = request.url.path
        if path.startswith("/object_info/"):
            kind = path.split("/")[-1]
            return httpx.Response(200, json={kind: info[kind]})
        if path == "/prompt":
            posts.append(json.loads(request.content)["prompt"])
            return httpx.Response(200, json={"prompt_id": "pilot", "node_errors": {}})
        if path == "/history/pilot":
            images = [
                dict(type="output", subfolder="flamoris", filename=f"{i}.png") for i in range(2)
            ]
            return httpx.Response(
                200,
                json={
                    "pilot": {
                        "status": {"completed": True, "status_str": "success"},
                        "outputs": {"8": {}, "18": {"images": images}},
                    }
                },
            )
        if path == "/view":
            if request.url.params["filename"].endswith(".png"):
                return httpx.Response(200, content=raw)
            assert request.url.params["filename"] == "adapter_96_steps_00001_.safetensors"
            header = json.dumps(
                {
                    "a.lora_down.weight": dict(dtype="BF16", shape=[2, 1], data_offsets=[0, 4]),
                    "a.lora_up.weight": dict(dtype="BF16", shape=[1, 2], data_offsets=[4, 8]),
                }
            ).encode()
            return httpx.Response(
                200, content=len(header).to_bytes(8, "little") + header + bytes(8)
            )
        if path == "/queue":
            return httpx.Response(200, json={"queue_running": [], "queue_pending": []})
        raise AssertionError(path)

    controller = GenerationController(settings, transport=httpx.MockTransport(handle))

    async def invoke(op, **args):
        return await controller.invoke(op, args, context=CallerContext.external())

    try:
        data = deepcopy(DATA)
        if multiple:
            for crop in data["crops"][1:]:
                crop["source"] = 2
        reg = await invoke("comfy.register", name="LoRA test", graph=data, declaration=PROFILE)
        params = {}
        for role, w in ({"sheet": 32, "sheet2": width} if multiple else {"sheet": width}).items():
            buf = io.BytesIO()
            Image.new("RGB", (w, 32)).save(buf, format="PNG")
            raw = buf.getvalue()
            key = uuid4().hex
            sha = hashlib.sha256(raw).hexdigest()
            await controller.uploads.begin(key, "image/png", len(raw), sha)
            await controller.uploads.write(key, 0, base64.b64encode(raw).decode(), sha)
            params[role] = (await controller.uploads.finish(key))["input_id"]
        if multiple:
            with pytest.raises(ValueError):
                await invoke(
                    "workflows.build", template=reg["id"], parameters={"sheet": params["sheet"]}
                )
        built = await invoke("workflows.build", template=reg["id"], parameters=params)
        submit = {"workflow_id": built["workflow_id"]}
        with pytest.raises(ControllerError):
            await controller.invoke("jobs.submit", submit, context=CallerContext.internal())
        if width < 224:
            with pytest.raises(SubmissionRejected):
                await invoke("jobs.submit", **submit)
            assert not posts
            return
        job = await invoke("jobs.submit", **submit)
        jid = job["job_id"]
        assert len(posts) == 1
        graph = posts[0]
        assert graph["8"]["inputs"]["prefix"] == f"flamoris-lora/{jid}/adapter"
        assert graph["2"]["inputs"]["image"] != "$sheet"
        if multiple:
            assert graph["3"]["inputs"]["image"] not in {"$sheet2", graph["2"]["inputs"]["image"]}
            assert graph["110"]["inputs"]["image"] == ["3", 0]
            assert {k: v["input_id"] for k, v in job["managed_inputs"].items()} == params
        assert graph["7"]["inputs"]["steps"] == 96
        assert (await invoke("jobs.status", job_id=jid))["status"] == "completed"
        result = await invoke("jobs.result", job_id=jid)
        assert result["lora"]["pairs"] == 1
        assert len(result["files"]) == 2
        assert len(posts) == 1
    finally:
        await controller.close()
