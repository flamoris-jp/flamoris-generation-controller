"""Synthetic MP4 intake and immutable upload tests."""

import base64
import hashlib

import pytest
from test_video import mp4

from flamoris_generation_controller.contracts import CallerContext
from flamoris_generation_controller.jobs import JobStore
from flamoris_generation_controller.runtime import GenerationController
from flamoris_generation_controller.video_input import validate_video_input


def test_silent_constant_rate_mp4():
    assert validate_video_input(mp4(frames=24, fps=24)) == {
        "width": 64,
        "height": 64,
        "fps": 24,
        "frames": 24,
        "has_audio": False,
    }


@pytest.mark.parametrize("data", [b"not mp4", b"\x00\x00\x00\x20ftypisom" + b"bad" * 20])
def test_invalid_mp4(data):
    with pytest.raises(ValueError):
        validate_video_input(data)


def test_frame_rate_limit():
    with pytest.raises(ValueError):
        validate_video_input(mp4(frames=5, fps=60))


async def test_managed_video_upload_and_image_role_rejection(settings):
    controller = GenerationController(settings)
    try:
        data = mp4(frames=24, fps=24)
        digest = hashlib.sha256(data).hexdigest()
        key = "a" * 32
        context = CallerContext.internal()
        await controller.invoke(
            "inputs.upload.begin",
            {
                "upload_id": key,
                "mime_type": "video/mp4",
                "size_bytes": len(data),
                "sha256": digest,
            },
            context=context,
        )
        await controller.invoke(
            "inputs.upload.write",
            {
                "upload_id": key,
                "offset": 0,
                "data_base64": base64.b64encode(data).decode(),
                "chunk_sha256": digest,
            },
            context=context,
        )
        result = await controller.invoke(
            "inputs.upload.finish", {"upload_id": key}, context=context
        )
        assert result["mime_type"] == "video/mp4"
        assert result["media_kind"] == "video"
        assert result["sha256"] == digest
        recorded = JobStore._managed_input_metadata({"source_video": result})["source_video"]
        assert recorded["mime_type"] == "video/mp4"
        assert recorded["sha256"] == digest
        assert recorded["source_kind"] == "upload"
        assert result == await controller.invoke("inputs.get", {"input_id": key}, context=context)
        # Staging keeps its original type-specific checks. Use a synthetic reservation.
        controller.jobs._active_job_id = "b" * 32
        try:
            with pytest.raises(ValueError, match="media type"):
                async with controller.inputs.stage(
                    "b" * 32, {"start_image": key}, {"start_image": {"image/png"}}
                ):
                    pytest.fail("video must not become an image input")
        finally:
            controller.jobs._active_job_id = None
    finally:
        await controller.close()


def test_video_job_provenance_retains_snapshot_identity():
    metadata = {
        "input_id": "a" * 32,
        "source_asset_id": "b" * 32 + ":000",
        "sha256": "c" * 64,
        "mime_type": "video/mp4",
        "size_bytes": 16 * 1024**2,
    }
    assert JobStore._managed_input_metadata({"source_video": metadata}) == {
        "source_video": metadata
    }
    with pytest.raises(ValueError):
        JobStore._managed_input_metadata(
            {"source_video": {**metadata, "source_asset_id": None, "source_kind": "upload"}}
        )
