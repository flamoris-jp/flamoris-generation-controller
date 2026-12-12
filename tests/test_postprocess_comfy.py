"""Synthetic fixed postprocess graph and media contract tests."""

import base64
import hashlib
import io
import json
from copy import deepcopy

import av
import httpx
import pytest
from PIL import Image
from test_video import mp4

from flamoris_generation_controller.jobs import GenerationBusyError
from flamoris_generation_controller.postprocess_comfy import (
    RifeRecipe,
    SeedVRRecipe,
    build_prompt,
    clip_from,
    finalize,
    prepare_provider_input,
    target_clip,
    validate_installed,
)
from flamoris_generation_controller.providers.base import SubmissionUnknown
from flamoris_generation_controller.runtime import GenerationController
from flamoris_generation_controller.video_postprocess import Clip


def test_rife_graph_and_duration():
    recipe = RifeRecipe(parameters={"source_video": "a" * 32})
    source = Clip(1920, 1080, 24, 96)
    output = target_clip(recipe, source)
    graph = build_prompt(recipe, "b" * 32, source, output)
    assert graph["3"]["inputs"]["ckpt_name"] == "rife426.pth"
    assert graph["3"]["inputs"]["multiplier"] == 2
    assert graph["4"]["inputs"]["height"] == 1080
    assert graph["5"]["inputs"]["batch_index"] == 190
    assert graph["8"]["inputs"]["fps"] == 48
    assert output.frames == 192 and output.duration == source.duration
    assert "audio" not in graph["8"]["inputs"]


def test_seedvr2_graph_and_limits():
    recipe = SeedVRRecipe(parameters={"source_video": "a" * 32, "width": 1920, "height": 1080})
    source = Clip(1280, 720, 24, 96)
    output = target_clip(recipe, source)
    graph = build_prompt(recipe, "b" * 32, source, output)
    assert graph["5"]["inputs"]["color_correction"] == "wavelet"
    assert graph["5"]["inputs"]["resolution"] == 1080
    assert graph["5"]["inputs"]["batch_size"] == 5
    assert output == Clip(1920, 1080, 24, 96)
    with pytest.raises(ValueError):
        target_clip(recipe, Clip(1280, 720, 24, 97))


def test_finalize_requires_exact_result():
    source_data = mp4(frames=24, fps=24)
    source = clip_from(source_data)
    recipe = RifeRecipe(parameters={"source_video": "a" * 32})
    target = target_clip(recipe, source)
    candidate = mp4(frames=48, fps=48)
    assert finalize(source_data, candidate, source, target) == candidate
    with pytest.raises(ValueError):
        finalize(source_data, mp4(frames=47, fps=48), source, target)


def test_padded_input_is_lossless_rgb():
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.width, stream.height = 66, 68
        stream.pix_fmt = "yuv420p"
        for _ in range(2):
            frame = av.VideoFrame.from_image(Image.new("RGB", (66, 68), "red"))
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
    original = buffer.getvalue()
    source = clip_from(original)
    recipe = RifeRecipe(parameters={"source_video": "a" * 32})
    padded = prepare_provider_input(recipe, original, source)
    with av.open(io.BytesIO(original)) as a, av.open(io.BytesIO(padded)) as b:
        source_frames = [frame.to_image() for frame in a.decode(video=0)]
        padded_frames = [frame.to_image() for frame in b.decode(video=0)]
    assert len(source_frames) == len(padded_frames) == 2
    for raw, result in zip(source_frames, padded_frames, strict=True):
        assert result.size == (128, 128)
        assert result.crop((0, 0, 66, 68)).tobytes() == raw.tobytes()
        assert result.getpixel((127, 127)) == raw.getpixel((65, 67))


def fixture_specs(recipe, source, target):
    graph = build_prompt(recipe, "a" * 32, source, target)
    types = {
        "LoadVideo": ["VIDEO"],
        "GetVideoComponents": ["IMAGE", "AUDIO", "FLOAT", "COMBO", "COMBO"],
        "RIFE VFI": ["IMAGE"],
        "ImageCrop": ["IMAGE"],
        "ImageFromBatch": ["IMAGE"],
        "ImageBatch": ["IMAGE"],
        "SeedVR2LoadDiTModel": ["SEEDVR2_DIT"],
        "SeedVR2LoadVAEModel": ["SEEDVR2_VAE"],
        "SeedVR2VideoUpscaler": ["IMAGE"],
        "CreateVideo": ["VIDEO"],
        "SaveVideo": ["VIDEO"],
    }
    result = {}
    for node in graph.values():
        cls = node["class_type"]
        fields = {}
        for key, value in node["inputs"].items():
            if isinstance(value, list):
                fields[key] = [types[graph[value[0]]["class_type"]][value[1]]]
            elif key == "file":
                fields[key] = [["fixture.mp4"]]
            elif type(value) is bool:
                fields[key] = ["BOOLEAN"]
            elif type(value) is int:
                fields[key] = ["INT"]
            elif type(value) is float:
                fields[key] = ["FLOAT"]
            else:
                fields[key] = ["STRING"]
        result[cls] = {
            "input": {"required": fields},
            "output": types[cls],
            "output_node": cls == "SaveVideo",
        }
    return result


@pytest.mark.parametrize("family", ["rife", "seedvr2"])
@pytest.mark.parametrize(
    "selector",
    [
        [["fixture.mp4"]],
        ["COMBO", {"options": [], "video_upload": True, "multiselect": False}],
        ["COMBO", {"options": ["fixture.mp4"], "video_upload": True}],
    ],
)
def test_postprocess_file_selector_before_managed_copy(family, selector):
    source = Clip(64, 64, 24, 2)
    recipe = (
        RifeRecipe(parameters={"source_video": "a" * 32})
        if family == "rife"
        else SeedVRRecipe(parameters={"source_video": "a" * 32, "width": 128, "height": 128})
    )
    target = target_clip(recipe, source)
    graph = build_prompt(recipe, "b" * 32, source, target)
    specs = fixture_specs(recipe, source, target)
    specs["LoadVideo"]["input"]["required"]["file"] = deepcopy(selector)
    original = deepcopy(specs)
    validate_installed(graph, specs)
    assert specs == original
    assert graph["1"]["inputs"]["file"] == "$source_video"


@pytest.mark.parametrize(
    "selector",
    [
        ["STRING"],
        ["COMFY_DYNAMICCOMBO_V3", {"options": []}],
        ["COMBO", {"options": []}],
        ["COMBO", {"options": [], "video_upload": False}],
        ["COMBO", {"options": [], "video_upload": True, "multiselect": True}],
        ["COMBO", {"options": [], "video_upload": True, "remote": {"route": "/files"}}],
        ["COMBO", {"options": [], "video_upload": True, "multi_select": False}],
    ],
)
def test_postprocess_file_selector_rejects_unsupported_contract(selector):
    source = Clip(64, 64, 24, 2)
    recipe = RifeRecipe(parameters={"source_video": "a" * 32})
    target = target_clip(recipe, source)
    graph = build_prompt(recipe, "b" * 32, source, target)
    specs = fixture_specs(recipe, source, target)
    specs["LoadVideo"]["input"]["required"]["file"] = selector
    with pytest.raises(ValueError):
        validate_installed(graph, specs)


@pytest.mark.parametrize("outcome", ["completed", "unknown"])
async def test_rife_shared_job_restart_and_transfer(settings, tmp_path, outcome):
    source_data = mp4(frames=24, fps=24)
    candidate = mp4(frames=48, fps=48)
    source = clip_from(source_data)
    recipe = RifeRecipe(parameters={"source_video": "a" * 32})
    specs = fixture_specs(recipe, source, target_clip(recipe, source))
    specs["LoadVideo"]["input"]["required"]["file"] = [
        "COMBO",
        {"options": [], "video_upload": True, "multiselect": False},
    ]
    shared = tmp_path / "shared"
    shared.mkdir()
    settings = settings.model_copy(
        update={
            "comfyui_input_root": shared,
            "rife_comfy_manifest": "sha256:" + "c" * 64,
            "declared_comfy_nodes": list(specs),
        }
    )
    posts = []
    state = {"done": False}

    def handle(request):
        path = request.url.path
        if path.startswith("/object_info/"):
            cls = path.rsplit("/", 1)[1]
            return httpx.Response(200, json={cls: specs[cls]})
        if path == "/queue":
            return httpx.Response(200, json={"queue_running": [], "queue_pending": []})
        if path == "/prompt":
            posts.append(json.loads(request.content)["prompt"])
            if outcome == "unknown":
                raise httpx.ReadTimeout("uncertain", request=request)
            return httpx.Response(200, json={"prompt_id": "rife-1", "node_errors": {}})
        if path == "/history/rife-1":
            filename = posts[0]["1"]["inputs"]["file"].split("/")[-1]
            prefix = posts[0]["9"]["inputs"]["filename_prefix"].split("/")[-1]
            return httpx.Response(
                200,
                json={
                    "rife-1": {
                        "status": {"completed": True, "status_str": "success"},
                        "outputs": {
                            "1": {
                                "images": [
                                    {
                                        "filename": filename,
                                        "subfolder": "flamoris-inputs",
                                        "type": "input",
                                    }
                                ]
                            },
                            "9": {
                                "images": [
                                    {
                                        "filename": prefix + "_00001_.mp4",
                                        "subfolder": "flamoris",
                                        "type": "output",
                                    }
                                ]
                            },
                        },
                    }
                }
                if state["done"]
                else {},
            )
        if path == "/view":
            return httpx.Response(200, content=candidate)
        raise AssertionError(path)

    transport = httpx.MockTransport(handle)
    controller = GenerationController(settings, transport=transport)
    try:
        digest = hashlib.sha256(source_data).hexdigest()
        key = recipe.parameters.source_video
        await controller.uploads.begin(key, "video/mp4", len(source_data), digest)
        await controller.uploads.write(key, 0, base64.b64encode(source_data).decode(), digest)
        await controller.uploads.finish(key)
        built = controller.workflows.build(recipe.template, recipe.parameters.model_dump())
        controller.workflows.save(built["workflow_id"])
        if outcome == "unknown":
            with pytest.raises(SubmissionUnknown):
                await controller.jobs.submit(built["workflow_id"])
        else:
            job = await controller.jobs.submit(built["workflow_id"])
            assert job["managed_inputs"]["source_video"]["sha256"] == digest
        job_id = controller.jobs._active_job_id
        assert len(posts) == 1
        with pytest.raises(GenerationBusyError):
            await controller.jobs.submit(built["workflow_id"])
    finally:
        await controller.close()
    controller = GenerationController(settings, transport=transport)
    try:
        state["done"] = True
        if outcome == "unknown":
            assert (await controller.jobs.status(job_id))["status"] == "unknown"
            assert list(shared.rglob("*.mp4"))
        else:
            assets = await controller.jobs.list_assets(job_id)
            receipt = await controller.transfers.prepare(assets["assets"][0]["asset_id"])
            assert receipt["sha256"] == hashlib.sha256(candidate).hexdigest()
        assert len(posts) == 1
    finally:
        await controller.close()
