"""Synthetic node metadata and FLAC tests for the fixed SeedVC ComfyUI graph."""

import base64
import hashlib
import io
import json
from fractions import Fraction

import av
import httpx
import pytest
from test_seedvc import params, wav

from flamoris_generation_controller.jobs import GenerationBusyError
from flamoris_generation_controller.providers.base import SubmissionUnknown
from flamoris_generation_controller.runtime import GenerationController
from flamoris_generation_controller.seedvc import validate_seedvc_output
from flamoris_generation_controller.seedvc_comfy import (
    build_seedvc_prompt,
    decode_seedvc_flac,
    seedvc_output_item,
    validate_seedvc_nodes,
)


def specs():
    return {
        "LoadAudio": {
            "input": {"required": {"audio": [["test.wav"]]}},
            "output": ["AUDIO"],
        },
        "SeedVCRun": {
            "input": {
                "required": {
                    "source_audio": ["AUDIO"],
                    "ref_audio": ["AUDIO"],
                    "steps": ["INT", {"min": 1, "max": 200}],
                    "speed": ["FLOAT", {"min": 0.5, "max": 2.0}],
                    "inference_cfg_rate": ["FLOAT", {"min": 0, "max": 1}],
                    "f0_condition": ["BOOLEAN"],
                    "auto_f0_adjust": ["BOOLEAN"],
                    "pitch_shift": ["INT", {"min": -24, "max": 24}],
                    "unload_model": ["BOOLEAN"],
                },
            },
            "output": ["AUDIO"],
        },
        "SaveAudio": {
            "input": {"required": {"audio": ["AUDIO"], "filename_prefix": ["STRING"]}},
            "output": ["AUDIO"],
            "output_node": True,
        },
    }


def flac(rate=44100):
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="flac") as container:
        stream = container.add_stream("flac", rate=rate, layout="mono")
        for offset in range(0, rate * 2, 1024):
            frame = av.AudioFrame(
                format="s16", layout="mono", samples=min(1024, rate * 2 - offset)
            )
            frame.sample_rate = rate
            frame.pts = offset
            frame.time_base = Fraction(1, rate)
            for plane in frame.planes:
                plane.update(bytes(plane.buffer_size))
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
    return buffer.getvalue()


def test_fixed_graph_and_live_schema():
    p = params(mode="singing")
    prompt = build_seedvc_prompt(p, "a" * 32)
    validate_seedvc_nodes(specs(), prompt)
    assert prompt["3"]["inputs"]["f0_condition"] is True
    assert prompt["3"]["inputs"]["auto_f0_adjust"] is False
    assert prompt["3"]["inputs"]["unload_model"] is True
    wrong = specs()
    wrong["SeedVCRun"]["input"]["required"]["ref_audio"] = ["IMAGE"]
    with pytest.raises(ValueError):
        validate_seedvc_nodes(wrong, prompt)


def test_flac_conversion_and_scope():
    p = params(mode="singing")
    wav = decode_seedvc_flac(flac(), p, 2)
    assert validate_seedvc_output(wav, p, 2)["sample_rate"] == 44100
    with pytest.raises(ValueError):
        decode_seedvc_flac(flac(rate=22050), p, 2)
    job = "a" * 32
    item = {
        "node_id": "4",
        "type": "output",
        "subfolder": "flamoris",
        "filename": job + "_00001.flac",
    }
    assert seedvc_output_item({"outputs": [item]}, job) == item
    with pytest.raises(ValueError):
        seedvc_output_item({"outputs": [{**item, "subfolder": "other"}]}, job)


@pytest.mark.parametrize("outcome", ["completed", "cancelled", "unknown"])
async def test_shared_seedvc_job_lifecycle(settings, tmp_path, outcome):
    shared = tmp_path / "shared"
    shared.mkdir()
    settings = settings.model_copy(
        update={
            "comfyui_input_root": shared,
            "seedvc_comfy_manifest": "sha256:" + "a" * 64,
            "declared_comfy_nodes": list(specs()),
        }
    )
    state = {"posts": [], "done": False}
    data = flac()

    def handle(request):
        path = request.url.path
        if path.startswith("/object_info/"):
            cls = path.rsplit("/", 1)[1]
            return httpx.Response(200, json={cls: specs()[cls]})
        if path == "/prompt":
            state["posts"].append(json.loads(request.content)["prompt"])
            if outcome == "unknown":
                raise httpx.ReadTimeout("uncertain", request=request)
            return httpx.Response(200, json={"prompt_id": "seedvc-1", "node_errors": {}})
        if path == "/queue":
            return httpx.Response(200, json={"queue_running": [], "queue_pending": []})
        if path == "/history/seedvc-1":
            prefix = state["posts"][0]["4"]["inputs"]["filename_prefix"].split("/")[-1]
            return httpx.Response(
                200,
                json={
                    "seedvc-1": {
                        "status": {
                            "completed": True,
                            "status_str": "success",
                            "messages": [["execution_interrupted", {}]]
                            if outcome == "cancelled"
                            else [],
                        },
                        "outputs": {
                            "4": {
                                "audio": [
                                    {
                                        "filename": prefix + "_00001.flac",
                                        "subfolder": "flamoris",
                                        "type": "output",
                                    }
                                ]
                            }
                        },
                    }
                }
                if state["done"]
                else {},
            )
        if path == "/view":
            return httpx.Response(200, content=data)
        raise AssertionError(path)

    transport = httpx.MockTransport(handle)
    controller = GenerationController(settings, transport=transport)
    try:
        for key, raw in (("a" * 32, wav()), ("b" * 32, wav(seconds=3))):
            digest = hashlib.sha256(raw).hexdigest()
            await controller.uploads.begin(key, "audio/wav", len(raw), digest)
            await controller.uploads.write(key, 0, base64.b64encode(raw).decode(), digest)
            await controller.uploads.finish(key)
        built = controller.workflows.build(
            "voice-convert",
            {"source_audio": "a" * 32, "reference_audio": "b" * 32, "mode": "singing"},
        )
        controller.workflows.save(built["workflow_id"])
        if outcome == "unknown":
            with pytest.raises(SubmissionUnknown):
                await controller.jobs.submit(built["workflow_id"])
        else:
            job = await controller.jobs.submit(built["workflow_id"])
            assert set(job["managed_inputs"]) == {"source_audio", "reference_audio"}
        job_id = controller.jobs._active_job_id
        assert len(state["posts"]) == 1
        for node in ("1", "2"):
            assert state["posts"][0][node]["inputs"]["audio"].startswith("flamoris-inputs/")
        assert len(list(shared.rglob("*.wav"))) == 2
        with pytest.raises(GenerationBusyError):
            await controller.jobs.submit(built["workflow_id"])
    finally:
        await controller.close()

    controller = GenerationController(settings, transport=transport)
    try:
        state["done"] = True
        if outcome == "unknown":
            assert (await controller.jobs.status(job_id))["status"] == "unknown"
            assert len(list(shared.rglob("*.wav"))) == 2
            with pytest.raises(GenerationBusyError):
                await controller.jobs.submit(built["workflow_id"])
        elif outcome == "cancelled":
            assert (await controller.jobs.cancel(job_id))["status"] == "cancelled"
        else:
            assets = await controller.jobs.list_assets(job_id)
            asset = assets["assets"][0]
            assert asset["mime_type"] == "audio/wav"
            receipt = await controller.transfers.prepare(asset["asset_id"])
            output = decode_seedvc_flac(data, params(mode="singing"), 2)
            assert receipt["sha256"] == hashlib.sha256(output).hexdigest()
        assert len(state["posts"]) == 1
    finally:
        await controller.close()
