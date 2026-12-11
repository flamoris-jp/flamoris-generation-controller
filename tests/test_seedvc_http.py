"""SeedVC HTTP adapter contract against a synthetic service, not a GPU test."""

import base64
import hashlib
import json

import httpx
import pytest
from test_seedvc import wav

from flamoris_generation_controller.contracts import CallerContext
from flamoris_generation_controller.jobs import GenerationBusyError
from flamoris_generation_controller.providers.base import SubmissionUnknown
from flamoris_generation_controller.runtime import GenerationController
from flamoris_generation_controller.seedvc import HTTP_PROFILE, UPSTREAM_REVISION

SPEECH = "sha256:" + "a" * 64
SINGING = "sha256:" + "b" * 64
TOKEN = "test-only-seedvc-credential-32-chars"


class Service:
    def __init__(self):
        self.posts = 0
        self.job = None
        self.status = "running"
        self.lost = False
        self.cancelled = False

    def handle(self, request):
        path = request.url.path
        if path == "/queue":
            return httpx.Response(200, json={"queue_running": [], "queue_pending": []})
        assert request.headers["authorization"] == "Bearer " + TOKEN
        if path == "/health":
            return httpx.Response(
                200,
                json={
                    "status": "ready",
                    "profile": HTTP_PROFILE,
                    "source_revision": UPSTREAM_REVISION,
                    "speech_model_revision": SPEECH,
                    "singing_model_revision": SINGING,
                },
            )
        if path == "/v1/conversions":
            self.posts += 1
            from email import policy
            from email.parser import BytesParser

            message = BytesParser(policy=policy.default).parsebytes(
                b"Content-Type: "
                + request.headers["content-type"].encode()
                + b"\r\nMIME-Version: 1.0\r\n\r\n"
                + request.content
            )
            parts = {
                part.get_param("name", header="content-disposition"): part.get_payload(decode=True)
                for part in message.iter_parts()
            }
            body = json.loads(parts["request"])
            self.job = body["execution_id"]
            assert body["model_revision"] == SINGING
            assert body["parameters"]["mode"] == "singing"
            assert set(parts) == {"request", "source_audio", "reference_audio"}
            for role in ("source_audio", "reference_audio"):
                assert hashlib.sha256(parts[role]).hexdigest() == body["input_sha256"][role]
            if self.lost:
                raise httpx.ReadTimeout("lost acceptance", request=request)
            return httpx.Response(202, json={"execution_id": self.job, "accepted": True})
        if path == f"/v1/conversions/{self.job}/result":
            return httpx.Response(
                200, content=wav(rate=44100), headers={"content-type": "audio/wav"}
            )
        if path == f"/v1/conversions/{self.job}/cancel":
            self.cancelled = True
            self.status = "cancelled"
        elif path != f"/v1/conversions/{self.job}":
            raise AssertionError(path)
        return httpx.Response(
            200, json={"execution_id": self.job, "model_revision": SINGING, "status": self.status}
        )


def configured(settings, service, tmp_path):
    path = tmp_path / "seedvc.json"
    path.write_text(
        json.dumps(
            {
                "url": "http://seedvc.invalid",
                "token": TOKEN,
                "source_revision": UPSTREAM_REVISION,
                "speech_model_revision": SPEECH,
                "singing_model_revision": SINGING,
            }
        )
    )
    return GenerationController(
        settings.model_copy(update={"seedvc_config": path}),
        transport=httpx.MockTransport(service.handle),
    )


async def upload(controller, key, data):
    digest = hashlib.sha256(data).hexdigest()
    await controller.uploads.begin(key, "audio/wav", len(data), digest)
    await controller.uploads.write(key, 0, base64.b64encode(data).decode(), digest)
    await controller.uploads.finish(key)


async def recipe(controller):
    await upload(controller, "a" * 32, wav())
    await upload(controller, "b" * 32, wav(seconds=3))
    return await controller.invoke(
        "workflows.build",
        {
            "template": "voice-convert",
            "parameters": {
                "source_audio": "a" * 32,
                "reference_audio": "b" * 32,
                "mode": "singing",
            },
        },
        context=CallerContext.internal(),
    )


@pytest.mark.parametrize("outcome", ["completed", "cancelled", "unknown"])
async def test_seedvc_shared_reservation_and_recovery(settings, tmp_path, outcome):
    service = Service()
    service.lost = outcome == "unknown"
    controller = configured(settings, service, tmp_path)
    try:
        built = await recipe(controller)
        assert built["schema_version"] == 12
        controller.workflows.save(built["workflow_id"])
        if outcome == "unknown":
            with pytest.raises(SubmissionUnknown):
                await controller.jobs.submit(built["workflow_id"])
        else:
            job = await controller.jobs.submit(built["workflow_id"])
            assert set(job["managed_inputs"]) == {"source_audio", "reference_audio"}
        job_id = controller.jobs._active_job_id
        with pytest.raises(GenerationBusyError):
            await controller.jobs.submit(built["workflow_id"])
    finally:
        await controller.close()

    controller = configured(settings, service, tmp_path)
    try:
        assert service.posts == 1
        if outcome == "unknown":
            assert (await controller.jobs.status(job_id))["status"] == "unknown"
            with pytest.raises(GenerationBusyError):
                await controller.jobs.submit(built["workflow_id"])
        elif outcome == "cancelled":
            assert (await controller.jobs.cancel(job_id))["status"] == "cancelled"
            assert service.cancelled
        else:
            service.status = "completed"
            assets = await controller.jobs.list_assets(job_id)
            asset = assets["assets"][0]
            assert asset["mime_type"] == "audio/wav"
            receipt = await controller.transfers.prepare(asset["asset_id"])
            assert receipt["sha256"] == hashlib.sha256(wav(rate=44100)).hexdigest()
        assert service.posts == 1
    finally:
        await controller.close()
