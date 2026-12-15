"""Standalone music stays inert while completed data and ambiguous jobs are retained."""

import base64
import io
import json
import wave

import pytest

from flamoris_generation_controller.config import Settings
from flamoris_generation_controller.durable import Records
from flamoris_generation_controller.jobs import GenerationBusyError, JobStore
from flamoris_generation_controller.transfers import AssetTransfers
from flamoris_generation_controller.workflows import RetiredRecipeError
from flamoris_generation_controller.yue2_native_comfy import validate_music_wav

RECIPE = {"schema_version": 5, "template": "music-generate", "parameters": {"style": "folk"}}


def test_obsolete_environment_cannot_enable_music(monkeypatch):
    monkeypatch.setenv("FLAMORIS_YUE2_CONFIG", "/unused/standalone.json")
    monkeypatch.setenv("FLAMORIS_YUE2_OUTPUT_ROOT", "/unused/publication")
    monkeypatch.setenv("FLAMORIS_YUE2_COMFY_CONFIG", "/approved/native.json")
    settings = Settings.from_env()
    assert str(settings.yue2_comfy_config) == "/approved/native.json"
    assert not {"yue2_config", "yue2_output_root"} & settings.model_dump().keys()


async def test_standalone_recipe_is_discoverable_but_never_executed(stores, settings, fake):
    recipes, jobs, _ = stores
    saved = "d" * 32
    settings.workflow_dir.mkdir(exist_ok=True)
    path = settings.workflow_dir / f"{saved}.json"
    original = json.dumps(RECIPE).encode()
    path.write_bytes(original)
    listing = recipes.list()
    assert saved in listing["saved_workflows"]
    assert "music-generate" not in {d["id"] for d in listing["descriptors"]}
    with pytest.raises(RetiredRecipeError):
        recipes.build("music-generate", RECIPE["parameters"])
    with pytest.raises(RetiredRecipeError):
        recipes.save(saved)
    with pytest.raises(RetiredRecipeError):
        await jobs.submit(saved)
    assert path.read_bytes() == original
    assert not jobs.activity()["busy"]
    assert fake.calls == []


async def test_standalone_reservation_blocks_replay_without_a_provider(stores, settings, fake):
    recipes, jobs, _ = stores
    image = recipes.build(
        "text-to-image", {"checkpoint": "base.safetensors", "positive_prompt": "flowers"}
    )
    job_id = "b" * 32
    record = {
        "job_id": job_id,
        "workflow_id": "c" * 32,
        "provider_id": "yue2",
        "operation": "music.generate",
        "execution_id": "possibly-running",
        "recipe": RECIPE,
    }
    Records(settings.output_dir, "job-authority").write("active.json", {"active": record})
    path = settings.output_dir / "job-authority/active.json"
    original = path.read_bytes()
    for _ in range(2):
        restored = JobStore(recipes, jobs.providers, jobs.capabilities, settings.output_dir)
        assert restored.activity()["retired_execution_requires_reconciliation"]
        status = await restored.status(job_id)
        assert status["status"] == "unknown" and status["retired_feature"]
        for call in (restored.cancel, restored.result):
            with pytest.raises(ValueError, match="Retired execution remains reserved"):
                await call(job_id)
        with pytest.raises(GenerationBusyError):
            await restored.submit(image["workflow_id"])
        assert path.read_bytes() == original
        assert fake.calls == []


def wav(*, channels=2, rate=48000, width=2):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(width)
        writer.setframerate(rate)
        writer.writeframes(b"\0" * channels * width * 480)
    return stream.getvalue()


async def test_standalone_archive_still_supports_bounded_transfer(stores, settings, fake):
    _, jobs, _ = stores
    job_id = "c" * 32
    archive = settings.output_dir / job_id
    archive.mkdir(parents=True)
    media = wav()
    (archive / "000.wav").write_bytes(media)
    record = {
        "job_id": job_id,
        "workflow_id": "d" * 32,
        "status": "completed",
        "provider_id": "yue2",
        "operation": "music.generate",
        "files": [{"file": "000.wav"}],
        "outputs": [{"role": "audio", "port": "audio", "role_index": 0}],
    }
    (archive / "metadata.json").write_text(json.dumps(record))
    assert (await jobs.status(job_id))["archived"] is True
    asset = (await jobs.list_assets(job_id))["assets"][0]
    assert asset["role"] == "audio"
    transfers = AssetTransfers(jobs)
    receipt = await transfers.prepare(asset["asset_id"])
    part = await transfers.read(asset["asset_id"], receipt["sha256"], 0)
    assert base64.b64decode(part["data_base64"]) == media
    assert fake.calls == []


def test_native_pcm_validation_keeps_the_audio_contract():
    assert validate_music_wav(wav(), 1) == {"channels": 2, "sample_rate": 48000, "frames": 480}
    for invalid in (wav(channels=1), wav(width=1), wav(rate=44100), wav()[:-1]):
        with pytest.raises(ValueError):
            validate_music_wav(invalid, 1)
