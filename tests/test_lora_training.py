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

from flamoris_generation_controller.config import LegacyWeight, LoraGrant, Settings
from flamoris_generation_controller.contracts import CallerContext, ControllerError
from flamoris_generation_controller.declared_comfy import validate
from flamoris_generation_controller.lora_training import PROFILE, compile_sheet
from flamoris_generation_controller.provenance import ExternalProvenance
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
    "key,value",
    [
        ("steps", 481),
        ("steps", 0),
        ("rank", 0),
        ("resolution", 0),
        ("resolution", 640),
        ("resolution", 1025),
        ("resolution", 768.0),
        ("resolution", 1024.0),
        ("resolution", "1024"),
        ("resolution", True),
        ("resolution", False),
        ("resolution", None),
        ("resolution", 256.0),
        ("resolution", "512"),
        ("crops", DATA["crops"] * 5),
        ("rank", 5),
        ("crops", []),
        ("prefix", "custom"),
    ],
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
        ("101", "width", 640),
        ("101", "width", 256.0),
        ("111", "height", 768),
        ("10", "width", 1024),
        ("7", "offloading", False),
    ]:
        graph, decl = compile_sheet(DATA)
        graph[node]["inputs"][key] = value
        with pytest.raises(ValueError, match="bounded"):
            validate(graph, decl, info, set(info))


@pytest.mark.parametrize("source", [0, 2, 5, 33, True, "1"])
def test_invalid_or_gapped_source(source):
    with pytest.raises(ValueError):
        compile_sheet({**DATA, "crops": [dict(DATA["crops"][0], source=source)]})


def test_four_sheets():
    crops = [dict(DATA["crops"][0], source=1 + i % 4, caption=f"pose {i}") for i in range(12)]
    legacy = {**DATA, "crops": crops, "steps": 168}
    graph, decl = compile_sheet(legacy)
    assert (graph, decl) == compile_sheet(dict(legacy, resolution=256, rank=2, seed=42))
    # Fingerprint of the synthetic graph and bindings produced by 2.5.0.
    raw = json.dumps((graph, decl), sort_keys=True).encode()
    assert hashlib.sha256(raw).hexdigest() == (
        "26b93c141d797580ac65fdbe8cd1051781d202161797f2d635fdc92356fa5572"
    )
    assert graph["7"]["inputs"]["steps"] == 168
    assert graph["101"]["inputs"]["width"] == 256
    info = specs(graph)
    validate(graph, decl, info, set(info))
    for i, crop in enumerate(crops):
        assert graph[str(100 + 10 * i)]["inputs"]["image"] == [str(crop["source"] + 1), 0]
        assert graph[str(103 + 10 * i)]["inputs"]["text"] == crop["caption"]
    decl["parameters"]["sheet3"]["targets"][0]["node"] = "2"
    with pytest.raises(ValueError):
        validate(graph, decl, info, set(info))


@pytest.mark.parametrize("count", [1, 5, 32])
@pytest.mark.parametrize("resolution", [256, 512, 768, 1024])
def test_maximum_crops_preserve_source_and_training_order(count, resolution):
    crops = [
        dict(source=1 + (31 - i) % count, x=i, y=0, side=32, caption=f"pose {i}") for i in range(32)
    ]
    graph, decl = compile_sheet(dict(DATA, crops=crops, resolution=resolution, steps=480, rank=4))
    info = specs(graph)
    validate(graph, decl, info, set(info))
    assert len(graph) == 203 + count
    assert graph["10"]["inputs"] == dict(width=512, height=512, batch_size=1)
    for i, crop in enumerate(crops):
        n = 100 + 10 * i
        role = "sheet" if crop["source"] == 1 else f"sheet{crop['source']}"
        loader = graph[graph[str(n)]["inputs"]["image"][0]]
        assert loader["inputs"]["image"] == "$" + role
        assert graph[str(n + 3)]["inputs"]["text"] == crop["caption"]
        original = graph[str(n)]["inputs"]
        assert (original["x"], original["y"], original["width"], original["height"]) == (
            crop["x"],
            crop["y"],
            crop["side"],
            crop["side"],
        )
        resize = graph[str(n + 1)]["inputs"]
        assert resize["image"] == [str(n), 0]
        assert resize["width"] == resize["height"] == resolution
        if i:
            assert graph[str(n + 4)]["inputs"]["samples2"] == [str(n + 2), 0]
            assert graph[str(n + 5)]["inputs"]["conditioning_2"] == [str(n + 3), 0]
    graph["411"]["inputs"]["height"] = 512 if resolution == 256 else 256
    with pytest.raises(ValueError, match="bounded"):
        validate(graph, decl, info, set(info))


def test_large_graph_exception_is_training_only():
    graph, decl = compile_sheet(DATA)
    graph.update({str(800 + i): graph["100"] for i in range(129)})
    del graph["7"]
    info = specs(compile_sheet(DATA)[0])
    with pytest.raises(ValueError, match="128"):
        validate(graph, decl, info, set(info))


@pytest.mark.parametrize(
    "multiple,resolution", [(1, 256), (2, 256), (32, 512), (32, 768), (32, 1024)]
)
@pytest.mark.parametrize("width", [223, 224])
async def test_mcp_training(tmp_path, width, multiple, resolution, monkeypatch):
    large = multiple == 32
    steps, rank = (480, 4) if large else (96, 2)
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
    actor = ExternalProvenance(issuer="test", subject="one") if multiple > 1 else None
    models = settings.model_root / "loras"
    models.mkdir()
    settings.comfyui_output_root = tmp_path / "weights"
    choices = []
    info["LoraLoader"] = {"input": {"required": {"lora_name": [choices]}}}

    saved_steps = steps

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
            assert (
                request.url.params["filename"] == f"adapter_{saved_steps}_steps_00001_.safetensors"
            )
            header = json.dumps(
                {
                    "a.lora_down.weight": dict(
                        dtype="BF16", shape=[rank, 1], data_offsets=[0, 2 * rank]
                    ),
                    "a.lora_up.weight": dict(
                        dtype="BF16", shape=[1, rank], data_offsets=[2 * rank, 4 * rank]
                    ),
                }
            ).encode()
            return httpx.Response(
                200, content=len(header).to_bytes(8, "little") + header + bytes(4 * rank)
            )
        if path == "/queue":
            return httpx.Response(200, json={"queue_running": [], "queue_pending": []})
        raise AssertionError(path)

    controller = GenerationController(settings, transport=httpx.MockTransport(handle))

    async def invoke(op, **args):
        return await controller.invoke(op, args, context=CallerContext.external(actor))

    try:
        data = deepcopy(DATA)
        if large:
            data.update(
                steps=steps,
                rank=rank,
                resolution=resolution,
                crops=[
                    dict(source=i + 1, x=192 if i == 31 else 0, y=0, side=32, caption=f"pose {i}")
                    for i in range(32)
                ],
            )
        elif multiple > 1:
            for crop in data["crops"][1:]:
                crop["source"] = 2
        reg = await invoke("comfy.register", name="LoRA test", graph=data, declaration=PROFILE)
        params = {}
        for i in range(1, multiple + 1):
            role = "sheet" if i == 1 else f"sheet{i}"
            w = width if i == multiple else 32
            buf = io.BytesIO()
            Image.new("RGB", (w, 32)).save(buf, format="PNG")
            raw = buf.getvalue()
            key = uuid4().hex
            sha = hashlib.sha256(raw).hexdigest()
            await controller.uploads.begin(key, "image/png", len(raw), sha)
            await controller.uploads.write(key, 0, base64.b64encode(raw).decode(), sha)
            params[role] = (await controller.uploads.finish(key))["input_id"]
        if multiple > 1:
            with pytest.raises(ValueError):
                await invoke(
                    "workflows.build", template=reg["id"], parameters={"sheet": params["sheet"]}
                )
        built = await invoke("workflows.build", template=reg["id"], parameters=params)
        submit = {"workflow_id": built["workflow_id"]}
        with pytest.raises(ControllerError):
            await controller.invoke("jobs.submit", submit, context=CallerContext.internal())
        if width < 224:
            with pytest.raises(SubmissionRejected, match="outside sheet"):
                await invoke("jobs.submit", **submit)
            assert not posts
            return
        if large:
            # Simulate an exhausted aggregate budget without allocating 128 MiB.
            with monkeypatch.context() as patch:
                patch.setattr("flamoris_generation_controller.inputs.MAX_JOB_BYTES", len(raw) * 2)
                with pytest.raises(SubmissionRejected, match="128 MiB"):
                    await invoke("jobs.submit", **submit)
            assert not posts
            assert not (await invoke("system.health"))["busy"]
        job = await invoke("jobs.submit", **submit)
        jid = job["job_id"]
        assert len(posts) == 1
        graph = posts[0]
        assert graph["8"]["inputs"]["prefix"] == f"flamoris-lora/{jid}/adapter"
        assert graph["2"]["inputs"]["image"] != "$sheet"
        if multiple > 1:
            assert graph["3"]["inputs"]["image"] not in {"$sheet2", graph["2"]["inputs"]["image"]}
            assert graph["110"]["inputs"]["image"] == ["3", 0]
            assert {k: v["input_id"] for k, v in job["managed_inputs"].items()} == params
        assert graph["7"]["inputs"]["steps"] == steps
        for node in graph.values():
            if node["class_type"] == "ImageScale":
                assert node["inputs"]["width"] == node["inputs"]["height"] == resolution
        assert graph["10"]["inputs"]["width"] == 512
        if large:
            await controller.close()
            controller = GenerationController(settings, transport=httpx.MockTransport(handle))
        assert (await invoke("jobs.status", job_id=jid))["status"] == "completed"
        result = await invoke("jobs.result", job_id=jid)
        expected = dict(
            sources=multiple,
            crops=len(data["crops"]),
            resolution=resolution,
            rank=rank,
            steps=steps,
            seed=42,
        )
        assert expected.items() <= result["lora"].items()
        assert result["lora"]["pairs"] == 1
        assert len(result["files"]) == 2
        assert len(posts) == 1
        await invoke("jobs.status", job_id=jid)
        await controller.close()
        # Reopen only the archive, with no live jobs.
        controller = GenerationController(settings, transport=httpx.MockTransport(handle))
        with pytest.raises(ControllerError, match="forbidden"):
            await invoke("loras.list")
        actor = ExternalProvenance(issuer="test", subject="two")
        grant = LoraGrant(**actor.model_dump(), legacy_jobs=[jid] if multiple > 1 else [])
        settings.lora_grants = [grant]
        assert (await invoke("loras.list"))["loras"] == []
        if multiple > 1:
            actor = ExternalProvenance(issuer="test", subject="one")
            grant.subject = actor.subject
        else:
            grant.legacy_jobs = [jid]
        (row,) = (await invoke("loras.list"))["loras"]
        assert expected.items() <= row.items()
        assert (await invoke("jobs.status", job_id=jid))["archived"]
        assert not row["registered"] and row["sha256"] == result["lora"]["sha256"]
        archived = settings.output_dir / jid / "metadata.json"
        if resolution == 1024:
            record = json.loads(archived.read_text())
            for mismatch in (768, 1024.0):
                record["lora"]["resolution"] = mismatch
                archived.write_text(json.dumps(record))
                assert not (await invoke("loras.list"))["loras"]
            del record["lora"]["resolution"]
            archived.write_text(json.dumps(record))
            assert (await invoke("loras.list"))["loras"][0]["resolution"] == resolution
        if multiple == 1:
            data = json.loads(archived.read_text())
            data.pop("lora")
            archived.write_text(json.dumps(data))
            assert not (await invoke("loras.list"))["loras"]
            grant.recovered[jid] = LegacyWeight(**{k: row[k] for k in ("sha256", "bytes", "pairs")})
        name = "sample_v1.safetensors"
        args = dict(job_id=jid, model_name=name, sha256=row["sha256"])
        with pytest.raises(ControllerError, match="forbidden"):
            await invoke("loras.register", **args)
        grant.allow_register = True
        with pytest.raises(ControllerError, match="forbidden"):
            await controller.invoke("loras.register", args, context=CallerContext.internal())
        for bad in ["../x.safetensors", "/x.safetensors", "folder/x.safetensors", "x.pt"]:
            with pytest.raises(ValueError):
                await invoke("loras.register", **{**args, "model_name": bad})
        source = settings.comfyui_output_root / result["lora"]["output"]
        source.parent.mkdir(parents=True)
        weights = handle(httpx.Request("GET", "http://test/view?filename=" + source.name)).content
        source.write_bytes(weights)
        source.chmod(0o600)
        target = models / name
        with pytest.raises(ControllerError, match="verification"):
            await invoke("loras.register", **{**args, "sha256": "a" * 64})
        source.write_bytes(weights[:-1] + b"x")
        with pytest.raises(ControllerError, match="verification"):
            await invoke("loras.register", **args)
        source.unlink()
        outside = tmp_path / "other"
        outside.write_bytes(weights)
        source.symlink_to(outside)
        with pytest.raises(ControllerError, match="verification"):
            await invoke("loras.register", **args)
        assert not list(models.iterdir())
        source.unlink()
        source.write_bytes(weights)
        source.chmod(0o600)
        target.symlink_to(outside)
        with pytest.raises(ControllerError, match="conflict"):
            await invoke("loras.register", **args)
        target.unlink()
        registered = await invoke("loras.register", **args)
        assert (
            registered["status"] == "registered" and registered["error"] == "lora_reflection_failed"
        )
        choices.append(name)
        again = await invoke("loras.register", **args)
        assert again["status"] == "already_registered" and again["ready"]
        assert target.read_bytes() == source.read_bytes() == weights
        assert source.stat().st_mode & 0o777 == 0o600
        (published,) = (await invoke("loras.list"))["loras"]
        assert published["model_name"] == name
        assert published["resolution"] == resolution
        model = await invoke("models.get", model_id="lora:" + name)
        assert model in (await invoke("models.list", kind="lora"))["models"]
        built = await invoke(
            "workflows.build",
            template="text-to-image-lora",
            parameters=dict(
                checkpoint=DATA["checkpoint"],
                positive_prompt="portrait",
                loras=[dict(name=name, strength_model=1.0, strength_clip=0.0)],
            ),
        )
        assert built["workflow_id"] and len(posts) == 1
        if resolution == 1024:
            alias = published["continuation_name"]
            assert alias == again["continuation_name"]
            assert int(alias.split("_steps_")[0].split("_")[-1]) == steps
            child = dict(data, existing_lora=alias, steps=120)
            child_args = dict(name="Continue", graph=child, declaration=PROFILE)
            with pytest.raises(ControllerError, match="not_available"):
                await invoke("comfy.register", **child_args)
            selector = ["[None]"]
            info["TrainLoraNode"]["input"]["required"]["existing_lora"] = [
                "COMBO",
                {"options": selector},
            ]
            publish_parent = dict(args, model_name=alias)
            assert not (await invoke("loras.register", **publish_parent))["ready"]
            with pytest.raises(ValueError, match="not installed"):
                await invoke("comfy.register", **child_args)
            selector.append(alias)
            assert (await invoke("loras.register", **publish_parent))["ready"]
            assert (await invoke("loras.register", **publish_parent))[
                "status"
            ] == "already_registered"
            assert (await invoke("loras.list"))["loras"][0]["model_name"] == name
            assert (models / alias).read_bytes() == target.read_bytes() == weights
            for override in [dict(rank=2), dict(checkpoint="other.safetensors")]:
                with pytest.raises(ControllerError, match="parent_mismatch"):
                    await invoke("comfy.register", **{**child_args, "graph": child | override})
            with pytest.raises(ControllerError, match="not_available"):
                forged = alias.replace("_480_steps_", "_481_steps_")
                await invoke(
                    "comfy.register", **dict(child_args, graph=dict(child, existing_lora=forged))
                )
            child_reg = await invoke("comfy.register", **child_args)
            built = await invoke("workflows.build", template=child_reg["id"], parameters=params)
            assert built["prompt"]["7"]["inputs"]["existing_lora"] == alias
            nxt = dict(workflow_id=built["workflow_id"])
            await invoke("workflows.save", **nxt)
            await controller.close()
            controller = GenerationController(settings, transport=httpx.MockTransport(handle))
            for other in [
                CallerContext.internal(),
                CallerContext.external(),
                CallerContext.external(ExternalProvenance(issuer="test", subject="other")),
            ]:
                with pytest.raises(ControllerError, match="forbidden"):
                    await controller.invoke("jobs.submit", nxt, context=other)
            other = ExternalProvenance(issuer="test", subject="not-owner")
            settings.lora_grants.append(LoraGrant(**other.model_dump(), allow_register=True))
            with pytest.raises(ControllerError, match="not_available"):
                await controller.invoke("jobs.submit", nxt, context=CallerContext.external(other))
            grant.allow_register = False
            with pytest.raises(ControllerError, match="forbidden"):
                await invoke("jobs.submit", **nxt)
            grant.allow_register = True
            (models / alias).write_bytes(weights[:-1] + b"x")
            with pytest.raises(ControllerError, match="verification"):
                await invoke("jobs.submit", **nxt)
            assert len(posts) == 1 and not (await invoke("system.health"))["busy"]
            (models / alias).write_bytes(weights)
            saved_steps = steps + child["steps"]
            child_job = await invoke("jobs.submit", **nxt)
            cid = child_job["job_id"]
            assert len(posts) == 2 and cid != jid
            assert posts[-1]["7"]["inputs"]["steps"] == 120
            assert posts[-1]["7"]["inputs"]["existing_lora"] == alias
            assert posts[-1]["8"]["inputs"]["prefix"] == f"flamoris-lora/{cid}/adapter"
            assert (await invoke("jobs.status", job_id=cid))["status"] == "completed"
            trained = (await invoke("jobs.result", job_id=cid))["lora"]
            assert trained["parent_job_id"] == jid and trained["existing_lora"] == alias
            assert trained["steps"] == 120 and trained["total_steps"] == 600
            path = settings.comfyui_output_root / trained["output"]
            path.parent.mkdir(parents=True)
            path.write_bytes(weights)
            new = await invoke(
                "loras.register",
                job_id=cid,
                model_name="child.safetensors",
                sha256=trained["sha256"],
            )
            assert "_600_steps_" in new["continuation_name"]
            assert target.read_bytes() == source.read_bytes() == weights
            assert len((await invoke("loras.list"))["loras"]) == 2
            child_archive = settings.output_dir / cid / "metadata.json"
            bad_record = json.loads(child_archive.read_text())
            bad_record["lora"]["total_steps"] = 120
            child_archive.write_text(json.dumps(bad_record))
            assert [r["job_id"] for r in (await invoke("loras.list"))["loras"]] == [jid]
        target.write_bytes(b"existing")
        with pytest.raises(ControllerError, match="conflict"):
            await invoke("loras.register", **args)
        assert target.read_bytes() == b"existing"
        rows = (await invoke("loras.list"))["loras"]
        assert not next(item for item in rows if item["job_id"] == jid)["registered"]
    finally:
        await controller.close()


@pytest.mark.parametrize("caption", ["", "a" * 513, None, 123, "bad/path", "$unsafe"])
def test_caption_limits(caption):
    with pytest.raises(ValueError):
        g, d = compile_sheet(dict(DATA, crops=[dict(DATA["crops"][0], caption=caption)]))
        info = specs(compile_sheet(DATA)[0])
        validate(g, d, info, set(info))


def test_training_node_policy_and_installed_bounds():
    g, d = compile_sheet(dict(DATA, steps=480, rank=4, resolution=1024))
    info = specs(g)
    info["ImageScale"]["input"]["required"]["width"] = ["INT", {"max": 768}]
    with pytest.raises(ValueError, match="installed node range"):
        validate(g, d, info, set(info))
    info = specs(g)
    info["TrainLoraNode"]["input"]["required"]["steps"] = ["INT", {"max": 256}]
    with pytest.raises(ValueError, match="installed node range"):
        validate(g, d, info, set(info))


@pytest.mark.parametrize("value", [None, "", "other.safetensors", "../path", 1, False])
def test_parent_is_not_an_arbitrary_model(value):
    with pytest.raises(ValueError):
        compile_sheet(dict(DATA, existing_lora=value))
    graph, decl = compile_sheet(DATA)
    graph["7"]["inputs"]["existing_lora"] = value
    info = specs(compile_sheet(DATA)[0])
    with pytest.raises(ValueError, match="bounded"):
        validate(graph, decl, info, set(info))


def test_continuation_keeps_checkpoint_fixed_and_does_not_change_base_recipe():
    from flamoris_generation_controller.lora_training import continuation_name, training_summary

    graph, decl = compile_sheet(DATA)
    assert graph["7"]["inputs"]["existing_lora"] == "[None]"
    assert "total_steps" not in training_summary(graph)
    alias = continuation_name(dict(job_id="a" * 32, steps=120, total_steps=600, sha256="b" * 64))
    graph, decl = compile_sheet(dict(DATA, existing_lora=alias, steps=4))
    assert training_summary(graph)["total_steps"] == 604
    info = specs(graph)
    validate(graph, decl, info, set(info))
    decl["parameters"]["checkpoint"]["enum"].append("other.safetensors")
    with pytest.raises(ValueError, match="bounded"):
        validate(graph, decl, info, set(info))
