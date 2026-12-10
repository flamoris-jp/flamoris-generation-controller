import pytest
from pydantic import ValidationError
from test_irodori_http import finish
from test_speech_reference import ReferenceServer, controller, upload

from flamoris_generation_controller.contracts import CallerContext
from flamoris_generation_controller.speech import SpeechParameters, speech_descriptor


@pytest.mark.parametrize("key", ["cfg_scale_speaker", "speaker_kv_scale"])
@pytest.mark.parametrize("value", [True, "2.5", -1, 10.1, float("nan"), float("inf")])
def test_invalid_speaker_controls(key, value):
    with pytest.raises(ValidationError):
        SpeechParameters(text="test", **{key: value})


def test_zero_cfg_positive_kv_and_retained_default_wire_shape():
    original = SpeechParameters(text="test").model_dump()
    assert "cfg_scale_speaker" not in original and "speaker_kv_scale" not in original
    assert SpeechParameters(text="test", cfg_scale_speaker=None).model_dump() == original
    assert SpeechParameters(text="test", cfg_scale_speaker=0).cfg_scale_speaker == 0
    with pytest.raises(ValidationError):
        SpeechParameters(text="test", speaker_kv_scale=0)
    spec = speech_descriptor(True)["parameters"]
    assert spec["cfg_scale_speaker"]["minimum"] == 0
    assert spec["speaker_kv_scale"]["exclusive_minimum"] == 0
    for key in ("cfg_scale_speaker", "speaker_kv_scale"):
        assert spec[key]["default"] is None and spec[key]["nullable"] is True


@pytest.mark.parametrize("reference", [False, True])
@pytest.mark.parametrize("cfg,kv", [(0, 1.25), (7.5, 2.0)])
async def test_controls_survive_save_reload_and_reach_http(settings, reference, cfg, kv):
    server = ReferenceServer()
    instance = controller(settings, server)
    try:
        parameters = {"text": "test", "cfg_scale_speaker": cfg, "speaker_kv_scale": kv}
        if reference:
            parameters["reference_audio"] = (await upload(instance))["input_id"]
        recipe = await instance.invoke(
            "workflows.build",
            {
                "template": "speech-reference" if reference else "speech-no-reference",
                "parameters": parameters,
            },
            context=CallerContext.internal(),
        )
        instance.workflows.save(recipe["workflow_id"])
        instance.workflows._recipes.clear()
        job = await instance.jobs.submit(recipe["workflow_id"])
        assert (
            await finish(instance.providers.get("irodori"), job["provider_execution_id"])
        ).status == "completed"
        assert len(server.posts) == 1
        sent = server.posts[0]["irodori"]
        assert sent["cfg_scale_speaker"] == cfg and sent["speaker_kv_scale"] == kv
        assert sent["no_ref"] is (not reference)
    finally:
        await instance.close()


def test_cli_forwards_overrides_and_preserves_omission():
    from pathlib import Path
    from types import SimpleNamespace

    from flamoris_generation_controller.providers.irodori import IrodoriProvider
    from flamoris_generation_controller.speech import SpeechRecipe

    provider = object.__new__(IrodoriProvider)
    provider.config = SimpleNamespace(
        python=Path("/python"),
        source_root=Path("/source"),
        checkpoint=Path("/model"),
        codec=Path("/codec"),
        model_device="cpu",
        codec_device="cpu",
    )
    for overrides in ({}, {"cfg_scale_speaker": 0, "speaker_kv_scale": 1.5}):
        args = provider._argv(SpeechRecipe(parameters={"text": "test", **overrides}), Path("/out"))
        for key in ("cfg_scale_speaker", "speaker_kv_scale"):
            option = "--" + key.replace("_", "-")
            assert (option in args) == (key in overrides)
            if key in overrides:
                assert float(args[args.index(option) + 1]) == overrides[key]
