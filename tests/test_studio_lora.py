import hashlib
import json
import wave
from uuid import uuid4

import httpx
import pytest
from PIL import Image
from test_lora_training import DATA, specs

from flamoris_generation_controller.config import Settings
from flamoris_generation_controller.contracts import CallerContext, ControllerError
from flamoris_generation_controller.jobs import GenerationBusyError
from flamoris_generation_controller.lora_training import compile_sheet
from flamoris_generation_controller.runtime import GenerationController
from flamoris_generation_controller.studio_lora import MusicOptions, music_graph, stage_music


def binding(path):
    return dict(
        path=path.name,
        size_bytes=path.stat().st_size,
        sha256="sha256:" + hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def test_music_windows(tmp_path, monkeypatch):
    monkeypatch.setenv("FLAMORIS_YUE2_TRAIN_STAGE", str(tmp_path))
    song = tmp_path / "sample.wav"
    with wave.open(str(song), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes(bytes(16000 * 2 * 3))
    lyrics = tmp_path / "lyrics.txt"
    lyrics.write_text("sample")
    source = dict(media=binding(song), lyrics=binding(lyrics))
    options = MusicOptions(allow_missing=[True], seconds=2)
    job = uuid4().hex
    digest = stage_music(tmp_path, [source], options, job)
    assert (tmp_path / job / "0.pcm").stat().st_size == 2 * 48000 * 4
    assert (
        json.loads((tmp_path / job / "dataset.json").read_bytes())["rows"][0]["lyrics"] == "sample"
    )
    graph = music_graph("music.safetensors", job, digest, options)
    assert graph["7"]["inputs"]["positive"] == ["2", 1]
    assert graph["8"]["inputs"]["prefix"].endswith(job + "/adapter")
    lyrics.write_text("stale!")
    with pytest.raises(ValueError):
        stage_music(tmp_path, [source], options, uuid4().hex)


@pytest.mark.parametrize("lost", [False, True])
async def test_start_and_restart(tmp_path, monkeypatch, lost):
    info = specs(compile_sheet(DATA)[0])
    settings = Settings(
        model_root=tmp_path / "models",
        workflow_dir=tmp_path / "recipes",
        output_dir=tmp_path / "out",
        declared_comfy_nodes=list(info),
    )
    root = settings.model_root / "checkpoints"
    root.mkdir(parents=True)
    (root / DATA["checkpoint"]).write_bytes(b"fake")
    picture = tmp_path / "sample.png"
    Image.new("RGB", (64, 64)).save(picture)
    owner = str(uuid4())
    grant = dict(kind="image", path=str(tmp_path), checkpoints=[DATA["checkpoint"]])
    monkeypatch.setenv("FLAMORIS_STUDIO_TRAINING", json.dumps({owner: {"album": grant}}))
    posts = []

    def handle(request):
        path = request.url.path
        if path.startswith("/object_info/"):
            kind = path.split("/")[-1]
            return httpx.Response(200, json={kind: info[kind]})
        if path == "/queue":
            return httpx.Response(200, json={"queue_running": [], "queue_pending": []})
        if path == "/upload/image":
            return httpx.Response(200, json={"name": "test.png", "type": "input"})
        if path == "/prompt":
            posts.append(json.loads(request.content)["prompt"])
            if lost:
                raise httpx.ReadTimeout("lost")
            return httpx.Response(200, json={"prompt_id": "pilot", "node_errors": {}})
        if path == "/history/pilot":
            return httpx.Response(
                200,
                json={
                    "pilot": {"status": {"completed": True, "status_str": "success"}, "outputs": {}}
                },
            )
        if path == "/view":
            header = json.dumps(
                {
                    "a.lora_down.weight": dict(dtype="BF16", shape=[2, 1], data_offsets=[0, 4]),
                    "a.lora_up.weight": dict(dtype="BF16", shape=[1, 2], data_offsets=[4, 8]),
                }
            ).encode()
            return httpx.Response(
                200, content=len(header).to_bytes(8, "little") + header + bytes(8)
            )
        raise AssertionError(path)

    def create():
        return GenerationController(settings, transport=httpx.MockTransport(handle))

    params = dict(DATA, crops=[dict(DATA["crops"][0], source=1)])
    manifest = dict(
        owner=owner,
        schema=1,
        dataset="album",
        kind="image",
        parameters=params,
        sources=[dict(media=binding(picture))],
    )

    def args():
        key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        return dict(owner=owner, request_id=key, manifest=manifest)

    ctx = CallerContext.internal()
    runtime = create()
    try:
        with pytest.raises(ControllerError):
            await runtime.invoke("training.start", args(), context=CallerContext.external())
        result = await runtime.invoke("training.start", args(), context=ctx)
        assert result["status"] == ("unknown" if lost else "queued"), result
        assert posts[0]["2"]["inputs"]["image"] == "test.png"
        assert runtime.jobs.activity()["busy"]
        assert await runtime.invoke("training.start", args(), context=ctx) == result
        manifest["name"] = "different"
        with pytest.raises(GenerationBusyError):
            await runtime.invoke("training.start", args(), context=ctx)
    finally:
        await runtime.close()
    runtime = create()
    try:
        assert runtime.jobs.activity()["busy"]
        status = dict(owner=owner, request_id=result["id"])
        with pytest.raises(ControllerError):
            await runtime.invoke("training.status", dict(status, owner=str(uuid4())), context=ctx)
        current = await runtime.invoke("training.status", status, context=ctx)
        assert current["status"] == ("unknown" if lost else "completed"), current
        assert runtime.jobs.activity()["busy"] == lost
        assert len(posts) == 1
    finally:
        await runtime.close()


async def test_music_submission_and_checkpoint(settings, tmp_path, monkeypatch):
    from test_yue2_native_execution import fixture_contract, stereo_flac

    base = settings.model_root / "checkpoints" / "base.safetensors"
    header = json.dumps({"vae.encoder.test": {}}).encode()
    base.write_bytes(len(header).to_bytes(8, "little") + header)
    _, info, config = fixture_contract(settings, tmp_path)
    config.declared_comfy_nodes.extend(["TrainLoraNode", "SaveLoRA"])
    monkeypatch.setenv("FLAMORIS_YUE2_TRAIN_STAGE", str(tmp_path))
    owner = str(uuid4())
    grant = dict(kind="music", path=str(tmp_path), yue2=True)
    monkeypatch.setenv("FLAMORIS_STUDIO_TRAINING", json.dumps({owner: {"songs": grant}}))
    song = tmp_path / "test.flac"
    song.write_bytes(stereo_flac(seconds=4))
    manifest = dict(
        owner=owner,
        schema=1,
        dataset="songs",
        kind="music",
        parameters=dict(seconds=2, steps=3, rank=4, allow_missing=[True]),
        sources=[dict(media=binding(song))],
    )
    key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    posts = []

    def handle(request):
        path = request.url.path
        if path.startswith("/object_info/"):
            kind = path.split("/")[-1]
            spec = (
                {"output": ["LATENT", "CONDITIONING"]}
                if kind == "FlamorisYuE2Dataset"
                else info.get(kind, {})
            )
            return httpx.Response(200, json={kind: spec})
        if path == "/queue":
            return httpx.Response(200, json={"queue_running": [], "queue_pending": []})
        if path == "/prompt":
            posts.append(json.loads(request.content)["prompt"])
            return httpx.Response(200, json={"prompt_id": "music", "node_errors": {}})
        raise AssertionError(path)

    runtime = GenerationController(config, transport=httpx.MockTransport(handle))
    try:
        result = await runtime.invoke(
            "training.start",
            dict(owner=owner, request_id=key, manifest=manifest),
            context=CallerContext.internal(),
        )
        assert result["status"] == "queued", result
        (graph,) = posts
        assert graph["2"]["inputs"]["job"] == result["job_id"]
        assert graph["7"]["inputs"]["rank"] == 4
        assert graph["7"]["inputs"]["steps"] == 3
        assert graph["8"]["class_type"] == "SaveLoRA"
    finally:
        await runtime.close()


def test_acoustic_node_stereo_and_text(tmp_path, monkeypatch):
    import importlib.util
    import sys
    from contextlib import nullcontext
    from pathlib import Path
    from types import ModuleType, SimpleNamespace

    torch = pytest.importorskip("torch")
    node_path = Path(__file__).parents[1] / "comfy_nodes" / "flamoris_yue2_dataset" / "__init__.py"
    spec = importlib.util.spec_from_file_location("test_dataset", node_path)
    node = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(node)
    modules = {
        name: ModuleType(name)
        for name in (
            "comfy",
            "comfy.model_management",
            "comfy.text_encoders",
            "comfy.text_encoders.yue2",
        )
    }
    for k, v in modules.items():
        monkeypatch.setitem(sys.modules, k, v)
    mm = modules["comfy.model_management"]
    modules["comfy"].model_management = mm
    mm.throw_exception_if_processing_interrupted = lambda: None
    mm.cuda_device_context = lambda _: nullcontext()
    mm.should_use_bf16 = lambda _: False
    modules["comfy.text_encoders.yue2"].ABC_END = 2
    modules["comfy.text_encoders.yue2"].MUSIC_START = 3
    job = uuid4().hex
    stage = tmp_path / job
    stage.mkdir()
    monkeypatch.setenv("FLAMORIS_YUE2_TRAIN_STAGE", str(tmp_path))
    raw = bytes(2 * 48000 * 4)
    (stage / "0.pcm").write_bytes(raw)
    record = dict(
        seconds=2, rows=[dict(style="test", lyrics="text", sha256=hashlib.sha256(raw).hexdigest())]
    )
    meta = json.dumps(record).encode()
    (stage / "dataset.json").write_bytes(meta)

    def encode(wave):
        assert wave.shape == (1, 96000, 2)
        return torch.zeros((1, 64, 50))

    def tokenize(style, lyrics, **kwargs):
        assert (style, lyrics) == ("test", "text")
        return {"prefix": [1]}

    def conditioning(prefix, ids, dtype):
        assert prefix == [1, 2] and ids == [3]
        return torch.zeros((1, 4, 16)), None

    vae = SimpleNamespace(encode=encode, audio_sample_rate=48000, downscale_ratio=1920)
    encoder = SimpleNamespace(set_clip_options=lambda _: None, _acoustic_conditioning=conditioning)
    clip = SimpleNamespace(
        cond_stage_model=encoder,
        patcher=SimpleNamespace(load_device="cpu"),
        tokenize=tokenize,
        load_model=lambda _: None,
    )
    latents, positive = node.YuE2Dataset().encode(clip, vae, job, hashlib.sha256(meta).hexdigest())
    assert latents["samples"].shape == (1, 64, 50)
    assert positive[0][1]["yue2_chunks"] == ((0, 50, 0, 4),)
