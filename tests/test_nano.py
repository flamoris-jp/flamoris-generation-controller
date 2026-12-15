import asyncio
import base64
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

import httpx
from PIL import Image

from flamoris_generation_controller.config import Settings
from flamoris_generation_controller.nano import ENDPOINT, TEMPLATE
from flamoris_generation_controller.providers.base import SubmissionRejected
from flamoris_generation_controller.runtime import GenerationController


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
