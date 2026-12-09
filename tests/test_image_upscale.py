"""Issue #37: synthetic interfaces/bytes only; these tests do not qualify installed models."""

import base64
import hashlib
import io
import json
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from PIL import Image

from flamoris_generation_controller.config import MODEL_FOLDERS, Settings
from flamoris_generation_controller.contracts import CallerContext, ModelsList
from flamoris_generation_controller.image_upscale import (
    input_dimensions,
    output_item,
    verified_image,
)
from flamoris_generation_controller.jobs import GenerationBusyError
from flamoris_generation_controller.models import ModelCatalog
from flamoris_generation_controller.providers.base import (
    ProviderError,
    SubmissionRejected,
    SubmissionUnknown,
)
from flamoris_generation_controller.runtime import GenerationController
from flamoris_generation_controller.workflows import WorkflowStore

MODELS = ("RealESRGAN_x4plus.pth", "realesr-animevideov3.pth")


def png(size=(128, 128), mode="RGB"):
    stream = io.BytesIO()
    Image.new(mode, size).save(stream, format="PNG")
    return stream.getvalue()


def installed():
    def spec(required, output, output_node=False):
        return {"input": {"required": required}, "output": output, "output_node": output_node}

    return {
        "LoadImage": spec({"image": [["example.png"]]}, ["IMAGE", "MASK"]),
        "UpscaleModelLoader": spec({"model_name": [list(MODELS)]}, ["UPSCALE_MODEL"]),
        "ImageUpscaleWithModel": spec(
            {"upscale_model": ["UPSCALE_MODEL"], "image": ["IMAGE"]}, ["IMAGE"]
        ),
        "ImageScale": spec(
            {
                "image": ["IMAGE"],
                "upscale_method": [["lanczos", "bicubic"]],
                "width": ["INT", {"min": 0, "max": 16384}],
                "height": ["INT", {"min": 0, "max": 16384}],
                "crop": [["disabled", "center"]],
            },
            ["IMAGE"],
        ),
        "SaveImage": spec({"images": ["IMAGE"], "filename_prefix": ["STRING"]}, [], True),
    }


@pytest.fixture(params=MODELS)
def upscale(tmp_path, request):
    settings = Settings(
        model_root=tmp_path / "models",
        workflow_dir=tmp_path / "workflows",
        output_dir=tmp_path / "outputs",
        comfyui_input_root=tmp_path / "shared",
        declared_comfy_nodes=list(installed()),
    )
    settings.comfyui_input_root.mkdir()
    approvals = {}
    for name in MODELS:
        path = settings.model_root / "upscale_models" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        data = ("NOT WEIGHTS: " + name).encode()
        path.write_bytes(data)
        approvals["upscale_model:" + name] = {
            "native_scale": 4,
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    settings = Settings.model_validate({**settings.model_dump(), "image_upscale_models": approvals})
    body = json.loads(
        (
            Path(__file__).parents[1] / "examples" / (request.param[:-4] + "-declared.json")
        ).read_text()
    )
    return settings, body, installed()


def store_for(settings, info):
    return WorkflowStore(
        ModelCatalog(settings), settings.workflow_dir, declared_comfy_nodes=list(info)
    )


def test_catalog_approval_and_env(upscale, monkeypatch):
    settings, body, info = upscale
    assert len(MODEL_FOLDERS) == 11
    catalog = ModelCatalog(settings)
    names = {row["name"] for row in catalog.list("upscale_model")}
    assert names == set(MODELS)
    name = body["graph"]["2"]["inputs"]["model_name"]
    row = catalog.approve_upscale(name)
    assert row["format"] == "pth" and row["native_scale"] == 4
    assert catalog.get(row["id"])["name"] == name
    assert ModelsList(kind="upscale_model").kind == "upscale_model"
    monkeypatch.setenv(
        "FLAMORIS_IMAGE_UPSCALE_MODELS",
        json.dumps({k: v.model_dump() for k, v in settings.image_upscale_models.items()}),
    )
    assert Settings.from_env().image_upscale_models == settings.image_upscale_models
    definition = store_for(settings, info).definitions.register(**body, node_specs=info)
    assert definition["metadata_schema_version"] == 3
    assert definition["image"] == {
        "profile": "declared-comfy-v1",
        "mode": "declared",
        "dimensions": {"mode": "graph"},
    }


def test_save_renumber_and_static_combo(upscale):
    settings, body, info = upscale
    info["UpscaleModelLoader"]["input"]["required"]["model_name"] = [
        "COMBO",
        {"options": list(MODELS)},
    ]
    store = store_for(settings, info)
    first = store.definitions.register(**body, node_specs=info)
    assert store.definitions.register(**body, node_specs=info)["duplicate"]
    built = store.build(first["id"], {"source_image": "a" * 32})
    store.save(built["workflow_id"])
    assert store_for(settings, info).get(built["workflow_id"]).schema_version == 10
    ids = {k: str(int(k) + 200) for k in body["graph"]}
    body["graph"] = {
        ids[k]: {
            "class_type": n["class_type"],
            "inputs": {
                key: [ids[value[0]], value[1]] if isinstance(value, list) else value
                for key, value in n["inputs"].items()
            },
        }
        for k, n in body["graph"].items()
    }
    for spec in body["declaration"]["parameters"].values():
        for target in spec["targets"]:
            target["node"] = ids[target["node"]]
    for target in body["declaration"]["constants"]:
        target["node"] = ids[target["node"]]
    body["declaration"]["output"]["node"] = ids["5"]
    second = store.definitions.register(**body, node_specs=info)
    assert first["id"] != second["id"]


@pytest.mark.parametrize(
    "fault",
    [
        "policy",
        "missing",
        "unapproved",
        "hash",
        "ambiguous",
        "escape",
        "constant_model",
        "parameter_model",
        "kind",
        "connection",
        "mask",
        "extra",
        "prefix",
        "crop",
        "zero",
        "float",
        "bound",
        "extra_parameter",
        "dynamic",
    ],
)
def test_registration_rejects(upscale, fault):
    settings, body, info = upscale
    name = body["graph"]["2"]["inputs"]["model_name"]
    model_path = settings.model_root / "upscale_models" / name
    param = body["declaration"]["parameters"]["upscale_model"]
    if fault == "policy":
        info.pop("UpscaleModelLoader")
    elif fault == "missing":
        model_path.unlink()
    elif fault == "unapproved":
        settings.image_upscale_models.clear()
    elif fault == "hash":
        model_path.write_bytes(b"different bytes")
    elif fault == "ambiguous":
        other = settings.model_root / "other"
        other.mkdir()
        (other / name).write_bytes(b"duplicate")
        settings.model_dirs["upscale_model"] = [model_path.parent, other]
    elif fault == "escape":
        param.update(default="../escape.pth", enum=["../escape.pth"])
        body["graph"]["2"]["inputs"]["model_name"] = "../escape.pth"
    elif fault == "constant_model":
        del body["declaration"]["parameters"]["upscale_model"]
        body["declaration"]["constants"].append({"node": "2", "input": "model_name"})
    elif fault == "parameter_model":
        param["role"] = "parameter"
        param.pop("model_kind")
    elif fault == "kind":
        param["model_kind"] = "unet"
    elif fault == "connection":
        body["graph"]["3"]["inputs"]["upscale_model"] = ["1", 0]
    elif fault == "mask":
        body["graph"]["3"]["inputs"]["image"] = ["1", 1]
    elif fault == "extra":
        body["graph"]["6"] = deepcopy(body["graph"]["2"])
    elif fault == "prefix":
        body["graph"]["5"]["inputs"]["filename_prefix"] = "other"
    elif fault == "crop":
        body["graph"]["4"]["inputs"]["crop"] = "center"
    elif fault in {"zero", "float", "bound"}:
        v = {"zero": 0, "float": 1920.5, "bound": 4097}[fault]
        body["graph"]["4"]["inputs"]["width"] = v
        body["declaration"]["parameters"]["target_width"]["default"] = v
    elif fault == "extra_parameter":
        body["declaration"]["parameters"]["method"] = {
            "type": "string",
            "role": "parameter",
            "label": "Method",
            "default": "lanczos",
            "targets": [{"node": "4", "input": "upscale_method"}],
        }
        body["declaration"]["constants"].pop(0)
    elif fault == "dynamic":
        info["UpscaleModelLoader"]["input"]["required"]["model_name"] = ["COMBO", {"remote": {}}]
    with pytest.raises(ValueError):
        store_for(settings, info).definitions.register(**body, node_specs=info)


@pytest.mark.parametrize("stage", ["build", "prompt"])
def test_model_change_checked_again(upscale, stage):
    settings, body, info = upscale
    store = store_for(settings, info)
    definition = store.definitions.register(**body, node_specs=info)
    built = store.build(definition["id"], {"source_image": "a" * 32})
    name = body["graph"]["2"]["inputs"]["model_name"]
    (settings.model_root / "upscale_models" / name).write_bytes(b"replacement")
    with pytest.raises(ValueError):
        if stage == "build":
            store.build(definition["id"], {"source_image": "a" * 32})
        else:
            store.prompt(store.get(built["workflow_id"]))
    # Revocation does not erase saved definition/read access.
    assert store.definitions.inspect(definition["id"])["id"] == definition["id"]


@pytest.mark.parametrize(
    "dimensions,target,valid",
    [
        ((640, 360), (1920, 1080), True),
        ((960, 540), (1920, 1080), True),
        ((1024, 1024), (4096, 4096), True),
        ((63, 63), (126, 126), False),
        ((1025, 1025), (2050, 2050), False),
        ((640, 360), (1920, 1088), False),
        ((640, 360), (640, 360), False),
        ((640, 360), (3200, 1800), False),
    ],
)
def test_input_resource_contract(dimensions, target, valid):
    expected = dict(zip(("width", "height"), target, strict=True))
    if valid:
        assert input_dimensions(png(dimensions), "image/png", expected) == dict(
            zip(("width", "height"), dimensions, strict=True)
        )
    else:
        with pytest.raises(ValueError):
            input_dimensions(png(dimensions), "image/png", expected)


@pytest.mark.parametrize("mode", ["RGBA", "L", "I;16"])
def test_unsupported_input_modes(mode):
    with pytest.raises(ValueError):
        input_dimensions(png((64, 64), mode), "image/png", {"width": 128, "height": 128})


def test_output_shape_and_ownership():
    expected = {"width": 128, "height": 128, "output_node": "5"}
    job_id = "a" * 32
    item = {
        "node_id": "5",
        "type": "output",
        "subfolder": "flamoris",
        "filename": job_id + "_00001_.png",
    }
    assert output_item({"outputs": [item]}, expected, job_id) == item
    for changes in (
        {"filename": "other.png"},
        {"subfolder": "flamoris/../"},
        {"type": "temp"},
        {"node_id": "6"},
    ):
        with pytest.raises(ValueError):
            output_item({"outputs": [{**item, **changes}]}, expected, job_id)
    for outputs in ([], [item, item]):
        with pytest.raises(ValueError):
            output_item({"outputs": outputs}, expected, job_id)
    assert verified_image(png(), expected)["width"] == 128
    for data in (b"broken PNG", png((128, 127)), png(mode="RGBA")):
        with pytest.raises(ValueError):
            verified_image(data, expected)


@pytest.mark.parametrize(
    "field,value", [("native_scale", 8), ("native_scale", True), ("sha256", "bad")]
)
def test_invalid_approval_settings(field, value):
    record = {"native_scale": 4, "sha256": "a" * 64, field: value}
    with pytest.raises(ValueError):
        Settings(image_upscale_models={"upscale_model:model.pth": record})


def test_blank_optional_approval_env_disables_slice(monkeypatch):
    monkeypatch.setenv("FLAMORIS_IMAGE_UPSCALE_MODELS", "")
    assert Settings.from_env().image_upscale_models == {}


def test_custom_root_symlink_and_large_weight(upscale, tmp_path):
    settings, body, info = upscale
    name = body["graph"]["2"]["inputs"]["model_name"]
    original = settings.model_root / "upscale_models" / name
    custom = tmp_path / "separate-model-store"
    custom.mkdir()
    copied = custom / name
    copied.write_bytes(original.read_bytes())
    settings.model_dirs["upscale_model"] = [custom]
    assert ModelCatalog(settings).approve_upscale(name)["native_scale"] == 4
    copied.unlink()
    copied.symlink_to(original)
    assert ModelCatalog(settings).list("upscale_model") == []
    copied.unlink()
    with copied.open("wb") as stream:
        stream.truncate(1024**3 + 1)
    with pytest.raises(ValueError, match="bound"):
        ModelCatalog(settings).approve_upscale(name)


def test_exif_rotation_and_transparent_rgb_rejected():
    stream = io.BytesIO()
    image = Image.new("RGB", (64, 64))
    exif = Image.Exif()
    exif[274] = 6
    image.save(stream, format="JPEG", exif=exif)
    with pytest.raises(ValueError):
        input_dimensions(stream.getvalue(), "image/jpeg", {"width": 128, "height": 128})
    stream = io.BytesIO()
    image.save(stream, format="PNG", transparency=(0, 0, 0))
    with pytest.raises(ValueError):
        input_dimensions(stream.getvalue(), "image/png", {"width": 128, "height": 128})


class Provider:
    def __init__(self, info, unknown=False, bad=False):
        self.info, self.unknown, self.bad = info, unknown, bad
        self.posts = []
        self.done = False
        self.download_error = False

    def handle(self, request):
        path = request.url.path
        if path.startswith("/object_info/"):
            key = path.rsplit("/", 1)[1]
            return httpx.Response(200, json={key: self.info[key]} if key in self.info else {})
        if path == "/prompt":
            self.posts.append(json.loads(request.content)["prompt"])
            if self.unknown:
                raise httpx.ReadTimeout("unknown acceptance", request=request)
            return httpx.Response(200, json={"prompt_id": "upscale-1", "node_errors": {}})
        if path == "/queue":
            return httpx.Response(200, json={"queue_running": [], "queue_pending": []})
        if path == "/history/upscale-1":
            prefix = self.posts[0]["5"]["inputs"]["filename_prefix"].split("/")[1]
            return httpx.Response(
                200,
                json={
                    "upscale-1": {
                        "status": {"completed": True, "status_str": "success", "messages": []},
                        "outputs": {
                            "5": {
                                "images": [
                                    {
                                        "filename": prefix + "_00001_.png",
                                        "subfolder": "flamoris",
                                        "type": "output",
                                    }
                                ]
                            }
                        },
                    }
                }
                if self.done
                else {},
            )
        if path == "/view":
            if self.download_error:
                return httpx.Response(503)
            return httpx.Response(200, content=b"corrupt" if self.bad else png())
        raise AssertionError(path)


async def prepare(controller, body):
    registered = await controller.invoke("comfy.register", body, context=CallerContext.external())
    data = png((64, 64))
    key = uuid4().hex
    digest = hashlib.sha256(data).hexdigest()
    await controller.uploads.begin(key, "image/png", len(data), digest)
    await controller.uploads.write(key, 0, base64.b64encode(data).decode(), digest)
    input_id = (await controller.uploads.finish(key))["input_id"]
    built = controller.workflows.build(
        registered["id"], {"source_image": input_id, "target_width": 128, "target_height": 128}
    )
    controller.workflows.save(built["workflow_id"])
    return built


@pytest.mark.parametrize(
    "fault", [None, "unknown", "invalid_output", "missing_receipt", "changed_spec", "download"]
)
async def test_job_lifecycle_and_recovery(upscale, fault):
    settings, body, info = upscale
    fake = Provider(info, unknown=fault == "unknown", bad=fault == "invalid_output")
    controller = GenerationController(settings, transport=httpx.MockTransport(fake.handle))
    built = await prepare(controller, body)
    try:
        if fault == "changed_spec":
            del info["UpscaleModelLoader"]
            with pytest.raises(SubmissionRejected):
                await controller.jobs.submit(built["workflow_id"])
            assert not fake.posts and controller.jobs._active_job_id is None
            return
        if fault == "unknown":
            with pytest.raises(SubmissionUnknown):
                await controller.jobs.submit(built["workflow_id"])
        else:
            await controller.jobs.submit(built["workflow_id"])
        job_id = controller.jobs._active_job_id
        with pytest.raises(GenerationBusyError):
            await controller.jobs.submit(built["workflow_id"])
    finally:
        await controller.close()
    if fault == "missing_receipt":
        (settings.output_dir / "image-upscale-receipts-v1" / (job_id + ".json")).unlink()
    # Retrieval of accepted work never requires the weights still to exist.
    for path in (settings.model_root / "upscale_models").glob("*.pth"):
        path.unlink()
    controller = GenerationController(settings, transport=httpx.MockTransport(fake.handle))
    try:
        assert len(fake.posts) == 1
        with pytest.raises(GenerationBusyError):
            await controller.jobs.submit(built["workflow_id"])
        if fault == "unknown":
            assert controller.jobs._active_job_id == job_id
            return
        fake.done = True
        if fault == "missing_receipt":
            with pytest.raises(ProviderError, match="receipt"):
                await controller.jobs.status(job_id)
            assert controller.jobs._active_job_id == job_id
            return
        if fault == "download":
            fake.download_error = True
            with pytest.raises(ProviderError):
                await controller.jobs.status(job_id)
            fake.download_error = False
        result = await controller.jobs.status(job_id)
        assert result["status"] == ("failed" if fault == "invalid_output" else "completed")
        if fault == "invalid_output":
            assert not result["outputs"] and not (settings.output_dir / job_id / "000.png").exists()
            return
        assert (settings.output_dir / job_id / "000.png").read_bytes() == png()
        assert result["image_upscale"]["sha256"] == hashlib.sha256(png()).hexdigest()
        assert len(fake.posts) == 1
    finally:
        await controller.close()
    controller = GenerationController(settings, transport=httpx.MockTransport(fake.handle))
    try:
        assets = await controller.jobs.list_assets(job_id)
        assert len(assets["assets"]) == 1
        assert assets["assets"][0]["materialized"]
        assert len(fake.posts) == 1
    finally:
        await controller.close()
