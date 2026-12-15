import base64
import io
import json

import av
import httpx
import pytest
from PIL import Image

from flamoris_generation_controller.config import Settings
from flamoris_generation_controller.omni import MODEL, OmniParameters, OmniProvider
from flamoris_generation_controller.providers.base import SubmissionRejected
from flamoris_generation_controller.runtime import GenerationController


def clip():
    data = io.BytesIO()
    with av.open(data, mode="w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.width, stream.height = 640, 360
        stream.pix_fmt = "yuv420p"
        image = Image.new("RGB", (640, 360), "blue")
        for _ in range(72):
            container.mux(stream.encode(av.VideoFrame.from_image(image)))
        container.mux(stream.encode())
    return data.getvalue()


def test_frames_and_confirmation():
    params = dict(prompt="Turn", duration=10, accept_google_charge=True, mode="frames")
    args = {**params, "references": ["a" * 32, "b" * 32]}
    parts = [{}, {"type": "image", "data": "first"}, {"type": "image", "data": "last"}]
    body = OmniProvider.body(parts, OmniParameters(**args))
    assert body["input"][:2] == parts[1:]
    assert body["response_format"]["duration"] == "10s"
    for patch in (
        {"duration": 11},
        {"references": []},
        {"references": ["a" * 32, "http://invalid"]},
        {"accept_google_charge": False},
        {"accept_google_charge": 1},
        {"mode": "text"},
    ):
        with pytest.raises(ValueError):
            OmniParameters(**{**args, **patch})
    assert OmniParameters(**{**args, "mode": "references", "duration": 15})


async def test_video_persistence_and_independent_budget(tmp_path):
    data = clip()
    calls = []

    def respond(request):
        calls.append(json.loads(request.content))
        part = dict(type="video", mime_type="video/mp4", data=base64.b64encode(data).decode())
        step = dict(type="model_output", content=[part])
        return httpx.Response(200, json={"steps": [step], "status": "completed"})

    key = tmp_path / "key"
    key.write_text("fixture-credential-only")
    settings = Settings(
        output_dir=tmp_path / "out",
        workflow_dir=tmp_path / "recipes",
        nano_key_file=key,
        nano_monthly_calls=2,
        omni_monthly_calls=1,
        declared_comfy_nodes=["LoadImage", "CreateVideo", "SaveVideo", "WanImageToVideo"],
    )
    c = GenerationController(settings, transport=httpx.MockTransport(respond))
    try:
        assert c.capabilities.resolve_workflow("registered-video").provider_id == "comfyui"
        assert c.capabilities.resolve_workflow(MODEL).provider_id == "gemini-omni"
        params = dict(
            prompt="Ocean", mode="text", duration=3, resolution="360p", accept_google_charge=True
        )
        workflow = c.workflows.build(MODEL, params)["workflow_id"]
        job = await c.jobs.submit(workflow)
        await c.providers.get("gemini-omni").close()
        result = await c.jobs.result(job["job_id"])
        assert result["status"] == "completed"
        assert result["outputs"][0]["role"] == "video_clip"
        assert (settings.output_dir / job["job_id"] / "000.mp4").read_bytes() == data
        assert calls[0]["model"] == MODEL and calls[0]["store"] is False
        with pytest.raises(SubmissionRejected):
            await c.jobs.submit(workflow)
        assert len(calls) == 1
        assert not (settings.output_dir / "nano-usage").exists()
    finally:
        await c.close()
