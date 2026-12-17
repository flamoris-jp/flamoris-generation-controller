import base64
import io
import json

import av
import httpx
import pytest
from flamoris_generation_controller.config import Settings
from flamoris_generation_controller.providers.base import SubmissionRejected
from PIL import Image

from flamoris_generation_controller import omni
from flamoris_generation_controller.nano import ENDPOINT
from flamoris_generation_controller.omni import MODEL, OmniParameters, OmniProvider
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
    assert body["response_format"]["resolution"] == "1080p"
    for explicit in ("360p", "720p", "1080p"):
        request = OmniProvider.body(parts, OmniParameters(**args, resolution=explicit))
        assert request["response_format"]["resolution"] == explicit
    assert body["response_format"]["duration"] == "10s"
    assert body["response_format"]["delivery"] == "uri"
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
        assert calls[0]["model"] == MODEL and calls[0]["store"] is True
        with pytest.raises(SubmissionRejected):
            await c.jobs.submit(workflow)
        assert len(calls) == 1
        assert not (settings.output_dir / "nano-usage").exists()
    finally:
        await c.close()


FILE = "https://generativelanguage.googleapis.com/v1beta/files/fixture-01"
DOWNLOAD = FILE + ":download?alt=media"
STORAGE = "https://storage.googleapis.com/test/clip.mp4?X-Goog-Signature=fixture"


def uri_result(uri):
    part = {"type": "video", "mime_type": "video/mp4", "uri": uri}
    step = {"type": "model_output", "content": [part]}
    return httpx.Response(200, json={"status": "completed", "steps": [step]})


async def submit_uri(tmp_path, respond):
    key = tmp_path / "secret"
    key.write_text("fixture-credential-only")
    cfg = Settings(
        output_dir=tmp_path / "out",
        workflow_dir=tmp_path / "recipes",
        nano_key_file=key,
        omni_monthly_calls=1,
    )
    c = GenerationController(cfg, transport=httpx.MockTransport(respond))
    try:
        params = dict(
            prompt="Ocean", mode="text", duration=3, resolution="360p", accept_google_charge=True
        )
        workflow = c.workflows.build(MODEL, params)["workflow_id"]
        job = await c.jobs.submit(workflow)
        await c.providers.get("gemini-omni").close()
        result = await c.jobs.result(job["job_id"])
        assert "fixture-credential-only" not in str(result)
        assert "googleapis.com" not in str(result)
        assert (c.jobs._active_job_id is not None) == (result["status"] == "unknown")
        usage = list((cfg.output_dir / "omni-usage").glob("*.json"))
        assert len(usage) == 1 and json.loads(usage[0].read_text()) == [job["job_id"]]
        if result["status"] == "failed":
            assert result["error"]["reason"] == "invalid_argument"
            assert "private prompt" not in str(result)
        return result["status"], cfg.output_dir / job["job_id"] / "000.mp4"
    finally:
        await c.close()


@pytest.mark.parametrize("redirect", [False, True])
async def test_uri_video_from_google(tmp_path, monkeypatch, redirect):
    monkeypatch.setattr(omni, "POLL_DELAY", 0)
    data = clip()
    calls = []
    responses = [
        uri_result(DOWNLOAD if redirect else "files/fixture-01"),
        httpx.Response(200, json={"state": "PROCESSING"}),
        httpx.Response(200, json={"state": "ACTIVE", "name": "files/fixture-01"}),
    ]
    if redirect:
        responses.append(
            httpx.Response(
                302,
                headers={
                    "location": STORAGE,
                    "set-cookie": "session=test; Domain=.googleapis.com; Path=/",
                },
            )
        )
    responses.append(httpx.Response(200, content=data))

    def respond(request):
        calls.append(request)
        return responses.pop(0)

    status, path = await submit_uri(tmp_path, respond)
    assert status == "completed" and path.read_bytes() == data
    assert [str(r.url) for r in calls] == [ENDPOINT, FILE, FILE, DOWNLOAD] + (
        [STORAGE] if redirect else []
    )
    assert [r.method for r in calls] == ["POST"] + ["GET"] * (len(calls) - 1)
    assert all(r.headers["x-goog-api-key"] == "fixture-credential-only" for r in calls[:4])
    if redirect:
        assert not {"x-goog-api-key", "authorization", "cookie"}.intersection(calls[-1].headers)


@pytest.mark.parametrize(
    ("uri", "metadata", "location", "expected"),
    [
        ("https://example.invalid/v1beta/files/fixture-01", None, None, []),
        (DOWNLOAD + "&extra=1", None, None, []),
        ("files/../fixture-01", None, None, []),
        (FILE, {"state": "FAILED"}, None, [FILE]),
        (FILE, {"state": "PROCESSING"}, None, [FILE, FILE]),
        (FILE, {"state": "ACTIVE", "sizeBytes": str(65 * 1024**2)}, None, [FILE]),
        (FILE, {"state": "ACTIVE", "name": "files/other"}, None, [FILE]),
        (FILE, {"state": "ACTIVE"}, "https://example.invalid/video", [FILE, DOWNLOAD]),
        (
            FILE,
            {"state": "ACTIVE"},
            "https://storage.googleapis.com.evil.invalid/",
            [FILE, DOWNLOAD],
        ),
        (FILE, {"state": "ACTIVE"}, STORAGE, [FILE, DOWNLOAD, STORAGE]),
        (FILE, {"state": "ACTIVE"}, None, [FILE, DOWNLOAD]),
    ],
)
async def test_uri_rejection_preserves_unknown(
    tmp_path, monkeypatch, uri, metadata, location, expected
):
    monkeypatch.setattr(omni, "POLL_DELAY", 0)
    monkeypatch.setattr(omni, "POLL_ATTEMPTS", 2)
    calls = []

    def respond(request):
        calls.append((request.method, str(request.url)))
        if request.method == "POST":
            return uri_result(uri)
        if str(request.url) == FILE:
            return httpx.Response(200, json=metadata)
        if location:
            return httpx.Response(307, headers={"location": location})
        return httpx.Response(200, content=b"not a video")

    status, path = await submit_uri(tmp_path, respond)
    assert status == "unknown" and not path.exists()
    assert calls == [("POST", ENDPOINT)] + [("GET", url) for url in expected]


@pytest.mark.asyncio
async def test_bad_request_is_sanitized(tmp_path):
    def respond(request):
        assert json.loads(request.content)["store"] is True
        return httpx.Response(
            400, json={"error": {"status": "INVALID_ARGUMENT", "message": "private prompt"}}
        )

    status, path = await submit_uri(tmp_path, respond)
    assert status == "failed" and not path.exists()


def configured(tmp_path):
    key = tmp_path / "key"
    key.write_text("fixture-credential-only")
    return Settings(
        output_dir=tmp_path / "out",
        workflow_dir=tmp_path / "recipes",
        nano_key_file=key,
        omni_monthly_calls=1,
    )


def text_params():
    return dict(
        prompt="Ocean", mode="text", duration=3, resolution="360p", accept_google_charge=True
    )


async def test_resume_on_restart_never_resubmits(tmp_path, monkeypatch):
    monkeypatch.setattr(omni, "POLL_DELAY", 0)
    cfg = configured(tmp_path)
    calls = []
    data = clip()

    def respond(request):
        calls.append(request.method)
        if request.method == "POST":
            assert json.loads(request.content)["background"] is True
            return httpx.Response(200, json={"id": "abc-123", "status": "in_progress"})
        if len(calls) == 2:
            raise httpx.ReadTimeout("private")
        if str(request.url) == ENDPOINT + "/abc-123":
            return httpx.Response(
                200,
                json={
                    "id": "abc-123",
                    "status": "completed",
                    "output_video": {"uri": "files/fixture-01"},
                },
            )
        if str(request.url) == FILE:
            return httpx.Response(200, json={"state": "ACTIVE"})
        assert str(request.url) == DOWNLOAD
        return httpx.Response(200, content=data)

    c = GenerationController(cfg, transport=httpx.MockTransport(respond))
    try:
        job = await c.jobs.submit(c.workflows.build(MODEL, text_params())["workflow_id"])
        jid = job["job_id"]
        await c.providers.get("gemini-omni").close()
        state = await c.jobs.status(jid)
        assert state["error"]["code"] == "omni_generation_timeout"
        assert "abc-123" not in str(state)
        assert (await c.jobs.cancel(jid))["status"] == "unknown"
    finally:
        await c.close()

    c = GenerationController(cfg, transport=httpx.MockTransport(respond))
    try:
        assert (await c.jobs.status(jid))["status"] == "running"
        await c.providers.get("gemini-omni").close()
        assert (await c.jobs.result(jid))["status"] == "completed"
        assert (cfg.output_dir / jid / "000.mp4").read_bytes() == data
        assert c.jobs._active_job_id is None
        assert calls == ["POST", "GET", "GET", "GET", "GET"]
    finally:
        await c.close()


async def test_legacy_wait_requires_explicit_local_cancel(tmp_path):
    cfg = configured(tmp_path)
    calls = []

    def respond(request):
        calls.append(request.method)
        raise httpx.ReadTimeout("no acknowledgement")

    c = GenerationController(cfg, transport=httpx.MockTransport(respond))
    try:
        job = await c.jobs.submit(c.workflows.build(MODEL, text_params())["workflow_id"])
        jid = job["job_id"]
        await c.providers.get("gemini-omni").close()
        assert (await c.jobs.cancel(jid))["status"] == "unknown"
        assert c.jobs._active_job_id == jid
    finally:
        await c.close()
    # Simulate a pre-receipt version using the same reservation journal.
    (cfg.output_dir / "omni-receipts").rename(cfg.output_dir / "fixture-receipts")
    c = GenerationController(cfg, transport=httpx.MockTransport(respond))
    try:
        assert (await c.jobs.status(jid))["status"] == "unknown"
        assert c.jobs._active_job_id == jid
        result = await c.jobs.cancel(jid)
        assert result["status"] == "cancelled"
        assert result["error"]["code"] == "omni_local_wait_closed"
        assert c.jobs._active_job_id is None
        assert calls == ["POST"]
    finally:
        await c.close()


async def test_active_search_and_confirmed_closure_are_scoped(tmp_path):
    from flamoris_generation_controller.provenance import ExternalProvenance

    from flamoris_generation_controller.contracts import CallerContext

    calls = []

    def respond(request):
        calls.append(request.method)
        raise httpx.ReadTimeout("no response")

    c = GenerationController(configured(tmp_path), transport=httpx.MockTransport(respond))
    owner = CallerContext.external(ExternalProvenance(issuer="fixture", subject="owner"))
    other = CallerContext.external(ExternalProvenance(issuer="fixture", subject="other"))
    try:
        wid = c.workflows.build(MODEL, text_params())["workflow_id"]
        jid = (await c.invoke("jobs.submit", {"workflow_id": wid}, context=owner))["job_id"]
        await c.providers.get("gemini-omni").close()
        q = {"job_id": "recent:unknown:gemini-omni"}
        result = await c.invoke("jobs.status", q, context=owner)
        assert result["jobs"][0]["job_id"] == jid and "Ocean" not in str(result)
        assert not (await c.invoke("jobs.status", q, context=other))["jobs"]
        assert not (await c.invoke("jobs.status", {"job_id": "recent:all:gemini"}, context=owner))[
            "jobs"
        ]
        with pytest.raises(ValueError):
            await c.invoke("jobs.status", q, context=CallerContext.external())
        assert (await c.invoke("jobs.cancel", {"job_id": jid}, context=owner))[
            "status"
        ] == "unknown"
        confirm = {"job_id": "confirmed-completed:" + jid}
        with pytest.raises(ValueError):
            await c.invoke("jobs.cancel", confirm, context=other)
        assert c.jobs.activity()["busy"]
        result = await c.invoke("jobs.cancel", confirm, context=owner)
        assert result["status"] == "cancelled" and not c.jobs.activity()["busy"]
        assert calls == ["POST"]
    finally:
        await c.close()


async def test_monitor_releases_on_completion_without_status_poll(tmp_path):
    import asyncio

    from flamoris_generation_controller.provenance import ExternalProvenance

    from flamoris_generation_controller.contracts import CallerContext

    data = clip()

    def respond(request):
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "output_video": {"mime_type": "video/mp4", "data": base64.b64encode(data).decode()},
            },
        )

    cfg = configured(tmp_path)
    owner = CallerContext.external(ExternalProvenance(issuer="fixture", subject="owner"))
    c = GenerationController(cfg, transport=httpx.MockTransport(respond))
    try:
        wid = c.workflows.build(MODEL, text_params())["workflow_id"]
        jid = (await c.invoke("jobs.submit", {"workflow_id": wid}, context=owner))["job_id"]
        async with asyncio.timeout(15):
            while c.jobs.activity()["busy"]:
                await asyncio.sleep(0.1)
        assert (cfg.output_dir / jid / "000.mp4").read_bytes() == data
    finally:
        await c.close()
    c = GenerationController(cfg, transport=httpx.MockTransport(respond))
    try:
        result = await c.invoke("jobs.status", {"job_id": "recent:completed"}, context=owner)
        assert result["jobs"][0]["job_id"] == jid
        assert "Ocean" not in str(result)
    finally:
        await c.close()


async def test_internal_wait_detach_is_scoped_and_never_replays(tmp_path):
    from flamoris_generation_controller.provenance import ExternalProvenance

    from flamoris_generation_controller.contracts import CallerContext

    calls = []

    def respond(request):
        calls.append(request.method)
        raise httpx.ReadTimeout("no response")

    c = GenerationController(configured(tmp_path), transport=httpx.MockTransport(respond))
    owner = CallerContext.external(ExternalProvenance(issuer="fixture", subject="owner"))
    other = CallerContext.external(ExternalProvenance(issuer="fixture", subject="other"))
    try:
        wid = c.workflows.build(MODEL, text_params())["workflow_id"]
        jid = (await c.invoke("jobs.submit", {"workflow_id": wid}, context=owner))["job_id"]
        await c.providers.get("gemini-omni").close()
        await c.jobs.status(jid)
        internal = CallerContext.internal()
        query = {"actor": owner.provenance.model_dump()}
        args = {**query, "job_id": jid, "confirm": "local-only"}
        assert (await c.invoke("jobs.external.wait", query, context=internal))["wait"] == jid
        with pytest.raises(ValueError):
            await c.invoke(
                "jobs.external.detach",
                {**args, "actor": other.provenance.model_dump()},
                context=internal,
            )
        with pytest.raises(ValueError):
            await c.invoke("jobs.external.detach", {**args, "job_id": "0" * 32}, context=internal)
        provider = c.providers.get("gemini-omni")
        provider.receipts.write(jid + ".json", {"id": "recoverable"})
        assert await c.invoke("jobs.external.wait", query, context=internal) == {"wait": None}
        provider.receipts.write(jid + ".json", {"submitted": True})
        assert c.jobs.activity()["busy"]
        assert await c.invoke("jobs.external.detach", args, context=internal) == {"detached": jid}
        assert not c.jobs.activity()["busy"]
        assert (await c.jobs.status(jid))["status"] == "unknown"
        with pytest.raises(ValueError):
            await c.invoke("jobs.external.detach", args, context=internal)
    finally:
        await c.close()
    c = GenerationController(configured(tmp_path), transport=httpx.MockTransport(respond))
    try:
        assert not c.jobs.activity()["busy"]
        assert (await c.jobs.status(jid))["error"]["code"] == "omni_local_wait_detached"
        assert calls == ["POST"]
    finally:
        await c.close()
