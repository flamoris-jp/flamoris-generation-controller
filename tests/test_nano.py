import asyncio
import base64
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import httpx
import pytest
from PIL import Image
from pydantic import SecretStr, ValidationError

from flamoris_generation_controller.config import Settings
from flamoris_generation_controller.nano import ENDPOINT, TEMPLATE
from flamoris_generation_controller.omni import MODEL as VIDEO_MODEL
from flamoris_generation_controller.providers.base import SubmissionRejected
from flamoris_generation_controller.runtime import GenerationController


@pytest.mark.parametrize("limit", ["1", "unlimited"])
async def test_env_credentials_cover_image_and_video(tmp_path, limit):
    secret = "fixture-environment-token"
    env = {
        "FLAMORIS_NANO_API_KEY": secret,
        "FLAMORIS_NANO_KEY_FILE": "",
        "FLAMORIS_NANO_MONTHLY_CALLS": limit,
        "FLAMORIS_OMNI_MONTHLY_CALLS": limit,
    }
    with patch.dict(os.environ, env, clear=True):
        settings = Settings.from_env(output_dir=tmp_path / "out", workflow_dir=tmp_path / "recipes")
    assert isinstance(settings.nano_api_key, SecretStr)
    assert secret not in repr(settings)
    assert "nano_api_key" not in settings.model_dump()
    assert "nano_api_key" not in settings.model_dump_json()
    # Shared host projects the Controller fields directly instead of serializing settings.
    core = Settings.model_validate({k: getattr(settings, k) for k in Settings.model_fields})
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(403)

    c = GenerationController(core, transport=httpx.MockTransport(respond))
    try:
        assert secret not in str(c.workflows.list())
        for template, provider, extra in (
            (TEMPLATE, "gemini", {}),
            (VIDEO_MODEL, "gemini-omni", {"duration": 3, "mode": "text"}),
        ):
            if limit == "unlimited":
                instance = c.providers.get(provider)
                for i in range(4):
                    instance.reserve(f"{i:032x}")
                with pytest.raises(SubmissionRejected):
                    instance.reserve(f"{0:032x}")
            params = {"prompt": "Ocean", "accept_google_charge": True, **extra}
            workflow = c.workflows.build(template, params)
            job = await c.jobs.submit(workflow["workflow_id"])
            await c.providers.get(provider).close()
            result = await c.jobs.result(job["job_id"])
            assert result["status"] == "failed" and secret not in str(result)
        assert len(calls) == 2
        for req in calls:
            assert str(req.url) == ENDPOINT
            assert req.headers["x-goog-api-key"] == secret
            assert secret.encode() not in req.content
    finally:
        await c.close()


async def test_blank_environment_key_keeps_paid_routes_disabled(tmp_path):
    with patch.dict(os.environ, {"FLAMORIS_NANO_API_KEY": "  "}, clear=True):
        settings = Settings.from_env(
            output_dir=tmp_path / "out",
            workflow_dir=tmp_path / "recipes",
            nano_monthly_calls=1,
            omni_monthly_calls=1,
        )
    c = GenerationController(settings)
    try:
        assert settings.nano_api_key is None
        templates = {item["id"] for item in c.workflows.list()["descriptors"]}
        assert not templates.intersection({TEMPLATE, VIDEO_MODEL})
    finally:
        await c.close()


@pytest.mark.parametrize(
    "overrides",
    [
        {"nano_key_file": "/fake-secret-path"},
        {"nano_api_key": "invalid fixture-token"},
        {"irodori_url": "http://localhost", "irodori_config": "fixture.json"},
    ],
)
def test_invalid_credentials_do_not_leak_in_validation(overrides):
    env = {"FLAMORIS_NANO_API_KEY": "synthetic-fixture-token"}
    with (
        patch.dict(os.environ, env, clear=True),
        pytest.raises(ValidationError) as error,
    ):
        Settings.from_env(**overrides)
    for detail in (str(error.value), repr(error.value), error.value.json()):
        assert "fixture-token" not in detail
        assert "/fake-secret-path" not in detail


class NanoTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        key = root / "key"
        key.write_text("fixture-credential-only")
        self.settings = Settings(
            output_dir=root / "out",
            workflow_dir=root / "recipes",
            nano_key_file=key,
            nano_monthly_calls=1,
        )
        self.calls = []
        self.mode = 200
        buf = io.BytesIO()
        Image.new("RGBA", (32, 32)).save(buf, "PNG")
        self.png = buf.getvalue()
        self.encoded = base64.b64encode(self.png).decode()
        self.controller = GenerationController(
            self.settings, transport=httpx.MockTransport(self.respond)
        )
        self.addAsyncCleanup(self.controller.close)
        self.params = dict(prompt="A blue cup", accept_google_charge=True, transparent=True)

    def respond(self, request):
        self.calls.append(request)
        if self.mode == 0:
            raise httpx.ReadTimeout("fixture")
        part = {"type": "image", "mime_type": "image/png", "data": self.encoded}
        step = {"type": "model_output", "content": [part]}
        return httpx.Response(self.mode, json={"steps": [step], "status": "completed"})

    async def generate(self, **params):
        c = self.controller
        recipe = c.workflows.build(TEMPLATE, {**self.params, **params})
        job = await c.jobs.submit(recipe["workflow_id"])
        await asyncio.wait_for(c.providers.get("gemini").close(), 2)
        return await c.jobs.result(job["job_id"])

    async def test_reference_and_budget(self):
        ids = []
        for _ in range(2):
            key = uuid4().hex
            digest = hashlib.sha256(self.png).hexdigest()
            uploads = self.controller.uploads
            await uploads.begin(key, "image/png", len(self.png), digest)
            await uploads.write(key, 0, self.encoded, digest)
            await uploads.finish(key)
            ids.append(key)
        result = await self.generate(references=ids)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(result["managed_inputs"]), 2)
        self.assertEqual(Path(result["files"][0]["file"]).read_bytes(), self.png)
        self.assertNotIn("fixture-credential-only", str(result))
        req = self.calls[0]
        self.assertEqual(str(req.url), ENDPOINT)
        body = json.loads(req.content)
        self.assertFalse(body["store"])
        self.assertEqual(len(body["input"]), 3)
        self.assertEqual(body["response_format"]["background"], "transparent")
        with self.assertRaises(SubmissionRejected):
            await self.generate()
        self.assertEqual(len(self.calls), 1)

    async def test_timeout_keeps_reservation(self):
        self.mode = 0
        self.assertEqual((await self.generate())["status"], "unknown")
        self.assertIsNotNone(self.controller.jobs._active_job_id)
        self.assertEqual(len(self.calls), 1)

    async def test_forbidden(self):
        self.mode = 403
        self.assertEqual((await self.generate())["status"], "failed")
        self.assertIsNone(self.controller.jobs._active_job_id)

    async def test_requires_opt_in(self):
        c = self.controller
        with self.assertRaises(ValueError):
            c.workflows.build(TEMPLATE, {"prompt": "hello"})
        with self.assertRaises(ValueError):
            c.workflows.build(TEMPLATE, {**self.params, "references": ["file:///tmp/x"]})
        await c.close()
        disabled = GenerationController(self.settings.model_copy(update={"nano_monthly_calls": 0}))
        self.addAsyncCleanup(disabled.close)
        with self.assertRaises(ValueError):
            disabled.workflows.build(TEMPLATE, self.params)
        self.assertFalse(self.calls)

    async def test_text_only_and_discovery(self):
        c = self.controller
        self.assertIn(TEMPLATE, [item["id"] for item in c.workflows.list()["descriptors"]])
        self.assertEqual(c.capabilities.resolve_workflow("text-to-image").provider_id, "comfyui")
        self.assertEqual((await self.generate(transparent=False))["status"], "completed")
        self.assertEqual(len(json.loads(self.calls[0].content)["input"]), 1)

    async def test_invalid_output_no_retry(self):
        self.encoded = "???"
        self.assertEqual((await self.generate())["status"], "unknown")
        self.assertEqual(len(self.calls), 1)
