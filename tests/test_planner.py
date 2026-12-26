import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from test_studio_lora import binding
from test_yue2_native_execution import fixture_contract, stereo_flac

from flamoris_generation_controller.contracts import CallerContext, ControllerError
from flamoris_generation_controller.planner import BATCH, COMPOSE, PLAN
from flamoris_generation_controller.providers.sheetsage2 import validate_input_wav
from flamoris_generation_controller.runtime import GenerationController

ABC = "X:1\nK:C\nC|"


class Sage:
    provider_id = "sheetsage2"

    async def submit_score(self, wav):
        assert validate_input_wav(wav) == pytest.approx(4)
        return SimpleNamespace(execution_id=uuid4().hex)

    async def inspect(self, key):
        return SimpleNamespace(status="completed")

    async def materialize(self, key, output):
        assert output == "score"
        return ABC.encode()

    async def close(self):
        pass


async def test_batch_train_compose(settings, tmp_path, monkeypatch):
    _, info, config = fixture_contract(settings, tmp_path)
    config.declared_comfy_nodes.append("SaveLoRA")
    owner = str(uuid4())
    grant = dict(kind="music", path=str(tmp_path), planner=True)
    monkeypatch.setenv("FLAMORIS_STUDIO_TRAINING", json.dumps({owner: {"songs": grant}}))
    monkeypatch.setenv("FLAMORIS_YUE2_TRAIN_STAGE", str(tmp_path))
    song = tmp_path / "test.flac"
    song.write_bytes(stereo_flac(seconds=4))
    graphs = []

    def handle(request):
        path = request.url.path
        if path.startswith("/object_info/"):
            kind = path.split("/")[-1]
            return httpx.Response(200, json={kind: info.get(kind, {})})
        if path == "/queue":
            return httpx.Response(200, json=dict(queue_running=[], queue_pending=[]))
        if path == "/prompt":
            graphs.append(json.loads(request.content)["prompt"])
            return httpx.Response(200, json=dict(prompt_id="demo", node_errors={}))
        if path == "/history/demo":
            outputs = {"9": {"text": [ABC]}} if len(graphs) == 2 else {}
            return httpx.Response(
                200,
                json={
                    "demo": dict(status=dict(completed=True, status_str="success"), outputs=outputs)
                },
            )
        if path == "/view":
            header = json.dumps(
                {
                    "model.lm_head.lora_down.weight": dict(
                        dtype="BF16", shape=[2, 1], data_offsets=[0, 4]
                    ),
                    "model.lm_head.lora_up.weight": dict(
                        dtype="BF16", shape=[1, 2], data_offsets=[4, 8]
                    ),
                }
            ).encode()
            return httpx.Response(
                200, content=len(header).to_bytes(8, "little") + header + bytes(8)
            )
        raise AssertionError(path)

    runtime = GenerationController(config, transport=httpx.MockTransport(handle))
    runtime.providers.register(Sage())

    async def call(op, **kwargs):
        return await runtime.invoke(
            "training." + op, dict(owner=owner, **kwargs), context=CallerContext.internal()
        )

    async def run(profile, params, sources=None):
        manifest = dict(
            schema=1,
            profile=profile,
            parameters=params,
            sources=sources or [],
            owner=owner,
            dataset="songs",
            kind="music",
        )
        key = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        r = await call("start", request_id=key, manifest=manifest)
        assert r["status"] in ("running", "queued"), r
        for _ in range(3):
            r = await call("status", request_id=key)
            if r["status"] == "completed":
                return r
        pytest.fail(str(r))

    try:
        batch = await run(
            BATCH,
            {},
            [dict(media=dict(binding(song), path="missing.flac")), dict(media=binding(song))],
        )
        assert batch["tracks"] == ["invalid_source", "ready"]
        assert (await call("score", request_id=batch["id"], index=1))["abc"] == ABC
        with pytest.raises(ControllerError):
            runtime.training.score(str(uuid4()), batch["id"], 1)
        trained = await run(
            PLAN,
            dict(
                parent=batch["id"],
                items=[dict(index=1, style="test")],
                rank=2,
                seed=42,
                steps=3,
                context=512,
            ),
        )
        assert graphs[0]["7"]["class_type"] == "FlamorisTrainPlanner"
        stage = tmp_path / trained["job_id"] / "dataset.json"
        assert json.loads(stage.read_bytes())["rows"][0]["style"] == "test"
        result = await run(
            COMPOSE, dict(parent=trained["id"], strength=1.0, seed=42, lyrics="", style="test")
        )
        assert result["abc"] == ABC
        assert graphs[1]["5"]["inputs"]["digest"] == trained["sha256"]
        assert graphs[1]["2"]["inputs"]["clip"] == ["5", 0]
    finally:
        await runtime.close()


def test_planner_cpu():
    torch = pytest.importorskip("torch")
    path = Path(__file__).parents[1] / "comfy_nodes" / "flamoris_yue2_dataset" / "__init__.py"
    spec = importlib.util.spec_from_file_location("planner_test", path)
    node = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(node)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = torch.nn.Linear(8, 16, bias=False)
            self.embed = torch.nn.Embedding(16, 8)

        def forward(self, x, dtype):
            return (self.embed(x),)

    model = Model()
    frozen = model.lm_head.weight.detach().clone()
    clip = SimpleNamespace(
        cond_stage_model=SimpleNamespace(model=model),
        patcher=SimpleNamespace(load_device="cpu"),
        tokenize=lambda *a, **kw: dict(prefix=[12, 13], abc_ids=[3] * 100),
        load_model=lambda _: None,
    )
    mm = SimpleNamespace(
        should_use_bf16=lambda _: False, throw_exception_if_processing_interrupted=lambda: None
    )
    with torch.inference_mode():
        result = node.fit(
            clip,
            [dict(abc=ABC, lyrics="", style="test")],
            2,
            3,
            80,
            42,
            mm,
            14,
            12,
            SimpleNamespace(update=lambda _: None),
        )
    assert torch.equal(frozen, model.lm_head.weight)
    assert all(p.grad is None for p in model.parameters())
    assert result["model.lm_head.lora_up.weight"].abs().sum() > 0
