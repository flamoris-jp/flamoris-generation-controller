"""Synthetic integration through the real Controller/job/client/asset pipeline."""

import hashlib
import io
import json

import av
import httpx
import pytest

from flamoris_generation_controller.jobs import GenerationBusyError
from flamoris_generation_controller.providers.base import SubmissionRejected, SubmissionUnknown
from flamoris_generation_controller.runtime import GenerationController
from flamoris_generation_controller.yue2_native import (
    NODES,
    SOURCE,
    NativeMusicConfig,
    NativeMusicRecipe,
    native_music_descriptor,
)
from flamoris_generation_controller.yue2_native_comfy import (
    PORTS,
    build_native_music_prompt,
    decode_native_music_flac,
    node_manifest,
)
from flamoris_generation_controller.yue2_native_parameters import NativeYuE2Parameters


REVISIONS = (SOURCE, "c194dd00cd42aa18d9dbf27d977bf6b85d9ea565")


def fixture_contract(settings, tmp_path, revision=SOURCE):
    checkpoint = "base.safetensors"
    payload = (settings.model_root / "checkpoints" / checkpoint).read_bytes()
    cfg = NativeMusicConfig(
        source_revision=revision,
        checkpoint=checkpoint,
        checkpoint_sha256=hashlib.sha256(payload).hexdigest(),
        node_manifest="sha256:" + "0" * 64,
    )
    recipe = NativeMusicRecipe(
        template="music-native-generate",
        profile_digest=cfg.digest,
        parameters=NativeYuE2Parameters(style="synthetic"),
    )
    prompt = build_native_music_prompt(recipe, cfg, "a" * 32)
    specs = {}
    for node in prompt.values():
        cls = node["class_type"]
        fields = {}
        for name, value in node["inputs"].items():
            if cls == "PreviewAny":
                fields[name] = ["*"]
            elif isinstance(value, list):
                fields[name] = [PORTS[prompt[value[0]]["class_type"]][value[1]]]
            elif name == "ckpt_name":
                fields[name] = [[checkpoint]]
            elif name == "mode":
                fields[name] = [["full", "melody"]]
            elif name == "sampler_name":
                fields[name] = [["dpm_2"]]
            elif name == "scheduler":
                fields[name] = [["sgm_uniform"]]
            else:
                fields[name] = [{str: "STRING", int: "INT", float: "FLOAT"}[type(value)]]
        specs[cls] = {
            "input": {"required": fields},
            "output": PORTS[cls],
            "output_node": cls in {"SaveAudio", "PreviewAny"},
        }
    cfg = NativeMusicConfig.model_validate(
        {**cfg.model_dump(), "node_manifest": node_manifest(specs)}
    )
    configpath = tmp_path / "native-music.json"
    configpath.write_text(cfg.model_dump_json())
    return (
        cfg,
        specs,
        settings.model_copy(
            update={"yue2_comfy_config": configpath, "declared_comfy_nodes": list(NODES)}
        ),
    )


def stereo_flac(seconds=1, rate=48000, layout="stereo"):
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="flac") as container:
        stream = container.add_stream("flac", rate=rate, layout=layout)
        for offset in range(0, int(seconds * rate), 1024):
            frame = av.AudioFrame(
                format="s16", layout=layout, samples=min(1024, int(seconds * rate) - offset)
            )
            frame.sample_rate = rate
            frame.pts = offset
            for plane in frame.planes:
                plane.update(bytes(plane.buffer_size))
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return buffer.getvalue()


class NativeFake:
    def __init__(self, specs):
        self.specs = specs
        self.prompts = []
        self.pending = []
        self.history = {}
        self.downloads = 0
        self.lost_ack = False
        self.flac = stereo_flac()

    def handle(self, request):
        path = request.url.path
        if path.startswith("/object_info/"):
            cls = path.rsplit("/", 1)[1]
            return httpx.Response(200, json={cls: self.specs[cls]})
        if path == "/queue" and request.method == "GET":
            return httpx.Response(200, json={"queue_running": [], "queue_pending": self.pending})
        if path == "/prompt":
            body = json.loads(request.content)
            self.prompts.append(body)
            self.pending.append([1, "native-1"])
            if self.lost_ack:
                raise httpx.ReadTimeout("synthetic lost ack")
            return httpx.Response(200, json={"prompt_id": "native-1", "node_errors": {}})
        if path.startswith("/history/"):
            return httpx.Response(200, json=self.history)
        if path == "/view":
            self.downloads += 1
            return httpx.Response(200, content=self.flac)
        if path == "/queue" and request.method == "POST":
            self.pending = []
            return httpx.Response(200, json={})
        raise AssertionError((request.method, path))

    def finish(self, score="X:1\nK:C\nCDEF|", status="success"):
        prompt = self.prompts[-1]["prompt"]
        job_id = self.prompts[-1]["client_id"]
        self.pending = []
        outputs = {}
        if "8" in prompt:
            outputs["8"] = {
                "audio": [
                    {"filename": job_id + "_00001.flac", "subfolder": "flamoris", "type": "output"}
                ]
            }
        if "9" in prompt:
            outputs["9"] = {"text": [score]}
        if "10" in prompt:
            outputs["10"] = {"text": ["1.0"]}
        self.history = {
            "native-1": {
                "status": {"completed": True, "status_str": status, "messages": []},
                "outputs": outputs,
            }
        }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "template,source",
    [
        ("music-compose", "generate"),
        ("music-native-generate", "generate"),
        ("music-native-generate", "provided"),
        ("music-native-generate", "off"),
    ],
)
@pytest.mark.parametrize("revision", REVISIONS)
async def test_native_music_real_pipeline(settings, tmp_path, template, source, revision):
    cfg, specs, settings = fixture_contract(settings, tmp_path, revision)
    assert native_music_descriptor(cfg, template)["native_music"]["source_revision"] == revision
    fake = NativeFake(specs)
    controller = GenerationController(settings, transport=httpx.MockTransport(fake.handle))
    try:
        parameters = {"style": "synthetic", "score_source": source}
        if source == "provided":
            parameters["abc"] = "X:1\nK:C\nCDEF|"
        result = controller.workflows.build(template, parameters)
        assert result["schema_version"] == 15 and result["prompt"] is None
        saved = controller.workflows.get(result["workflow_id"])
        assert controller.workflows.parse(saved.model_dump()) == saved
        job = await controller.jobs.submit(result["workflow_id"])
        assert len(fake.prompts) == 1
        with pytest.raises(GenerationBusyError):
            await controller.jobs.submit(result["workflow_id"])
        fake.finish()
        assets = await controller.jobs.list_assets(job["job_id"])
        # listing may need a completed observation first
        if not assets.get("assets"):
            await controller.jobs.status(job["job_id"])
            assets = await controller.jobs.list_assets(job["job_id"])
        expected = (
            {"metadata"}
            | ({"audio"} if template != "music-compose" else set())
            | ({"score"} if source != "off" else set())
        )
        assert {item["role"] for item in assets["assets"]} == expected
        for item in assets["assets"]:
            receipt = await controller.transfers.prepare(item["asset_id"])
            assert receipt["sha256"] and receipt["size_bytes"] > 0
        assert fake.downloads == (0 if template == "music-compose" else 1)
        assert controller.jobs.activity()["busy"] is False
    finally:
        await controller.close()


@pytest.mark.asyncio
async def test_restart_recovers_native_ack_without_replaying(settings, tmp_path):
    _cfg, specs, settings = fixture_contract(settings, tmp_path)
    fake = NativeFake(specs)
    c = GenerationController(settings, transport=httpx.MockTransport(fake.handle))
    workflow = c.workflows.build("music-compose", {"style": "synthetic"})["workflow_id"]
    job = await c.jobs.submit(workflow)
    await c.close()
    c = GenerationController(settings, transport=httpx.MockTransport(fake.handle))
    try:
        assert c.jobs.activity()["busy"] is True
        with pytest.raises(GenerationBusyError):
            await c.jobs.submit(c.workflows.build("music-compose", {"style": "new"})["workflow_id"])
        fake.finish()
        assert (await c.jobs.status(job["job_id"]))["status"] == "completed"
        assert len(fake.prompts) == 1
    finally:
        await c.close()


@pytest.mark.asyncio
async def test_lost_ack_and_queue_disappearance_never_resubmit(settings, tmp_path):
    _cfg, specs, settings = fixture_contract(settings, tmp_path)
    fake = NativeFake(specs)
    fake.lost_ack = True
    c = GenerationController(settings, transport=httpx.MockTransport(fake.handle))
    try:
        workflow = c.workflows.build("music-compose", {"style": "synthetic"})["workflow_id"]
        with pytest.raises(SubmissionUnknown):
            await c.jobs.submit(workflow)
        assert c.jobs.activity()["busy"] is True
        with pytest.raises(GenerationBusyError):
            await c.jobs.submit(workflow)
        assert len(fake.prompts) == 1
    finally:
        await c.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("revision", REVISIONS)
async def test_manifest_or_model_mutation_rejects_before_post(settings, tmp_path, revision):
    _cfg, specs, settings = fixture_contract(settings, tmp_path, revision)
    fake = NativeFake(specs)
    c = GenerationController(settings, transport=httpx.MockTransport(fake.handle))
    try:
        workflow = c.workflows.build("music-compose", {"style": "synthetic"})["workflow_id"]
        specs["PreviewAny"]["output"] = ["AUDIO"]
        with pytest.raises(SubmissionRejected, match="node_interface"):
            await c.jobs.submit(workflow)
        assert not fake.prompts and c.jobs.activity()["busy"] is False
    finally:
        await c.close()


def test_audio_decode_limits_and_score_capture_are_not_quality_claims():
    assert decode_native_music_flac(stereo_flac(), 1)[:4] == b"RIFF"
    for data in [
        b"bad",
        stereo_flac(rate=44100),
        stereo_flac(layout="mono"),
        stereo_flac(seconds=2),
    ]:
        with pytest.raises(ValueError):
            decode_native_music_flac(data, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("revision", REVISIONS)
async def test_checkpoint_change_rejects_before_post(settings, tmp_path, revision):
    _cfg, specs, settings = fixture_contract(settings, tmp_path, revision)
    fake = NativeFake(specs)
    c = GenerationController(settings, transport=httpx.MockTransport(fake.handle))
    try:
        workflow = c.workflows.build("music-compose", {"style": "synthetic"})["workflow_id"]
        (settings.model_root / "checkpoints" / "base.safetensors").write_bytes(b"changed bytes")
        with pytest.raises(SubmissionRejected, match="checkpoint"):
            await c.jobs.submit(workflow)
        assert fake.prompts == [] and c.jobs.activity()["busy"] is False
    finally:
        await c.close()


@pytest.mark.asyncio
async def test_queued_cancel_without_terminal_history_stays_reserved(settings, tmp_path):
    _cfg, specs, settings = fixture_contract(settings, tmp_path)
    fake = NativeFake(specs)
    c = GenerationController(settings, transport=httpx.MockTransport(fake.handle))
    try:
        workflow = c.workflows.build("music-compose", {"style": "synthetic"})["workflow_id"]
        job = await c.jobs.submit(workflow)
        assert (await c.jobs.cancel(job["job_id"]))["status"] == "unknown"
        assert c.jobs.activity()["busy"] is True
        with pytest.raises(GenerationBusyError):
            await c.jobs.submit(workflow)
    finally:
        await c.close()


@pytest.mark.asyncio
async def test_foreign_output_namespace_fails_closed(settings, tmp_path):
    _cfg, specs, settings = fixture_contract(settings, tmp_path)
    fake = NativeFake(specs)
    c = GenerationController(settings, transport=httpx.MockTransport(fake.handle))
    try:
        workflow = c.workflows.build("music-native-generate", {"style": "synthetic"})["workflow_id"]
        job = await c.jobs.submit(workflow)
        fake.finish()
        fake.history["native-1"]["outputs"]["8"]["audio"][0]["filename"] = "../foreign.flac"
        assert (await c.jobs.status(job["job_id"]))["status"] == "failed"
        assert fake.downloads == 0
    finally:
        await c.close()


def test_revision_is_exact_and_part_of_immutable_profile(settings, tmp_path):
    old, _, _ = fixture_contract(settings, tmp_path)
    revised = NativeMusicConfig.model_validate(
        {**old.model_dump(), "source_revision": REVISIONS[1]}
    )
    assert NativeMusicConfig.model_validate_json(old.model_dump_json()).digest == old.digest
    assert old.digest != revised.digest
    for revision in ("0" * 40, REVISIONS[1][:12], REVISIONS[1].upper()):
        with pytest.raises(ValueError):
            NativeMusicConfig.model_validate({**old.model_dump(), "source_revision": revision})
    recipe = NativeMusicRecipe(
        template="music-native-generate",
        profile_digest=old.digest,
        parameters=NativeYuE2Parameters(style="synthetic"),
    )
    with pytest.raises(ValueError):
        build_native_music_prompt(recipe, revised, "a" * 32)


@pytest.mark.asyncio
@pytest.mark.parametrize("revision", REVISIONS)
async def test_valid_interface_manifest_drift_rejects_before_post(settings, tmp_path, revision):
    _cfg, specs, settings = fixture_contract(settings, tmp_path, revision)
    fake = NativeFake(specs)
    c = GenerationController(settings, transport=httpx.MockTransport(fake.handle))
    try:
        workflow = c.workflows.build("music-compose", {"style": "synthetic"})["workflow_id"]
        specs["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0].append(
            "synthetic-other.safetensors"
        )
        with pytest.raises(SubmissionRejected, match="node_manifest"):
            await c.jobs.submit(workflow)
        assert not fake.prompts and c.jobs.activity()["busy"] is False
    finally:
        await c.close()
