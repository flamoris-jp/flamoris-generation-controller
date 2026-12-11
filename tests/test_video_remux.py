"""Synthetic AAC remux fixtures; no production media."""

import io
from fractions import Fraction

import av
import pytest
from PIL import Image
from test_video import mp4

from flamoris_generation_controller.video_input import validate_video_input
from flamoris_generation_controller.video_remux import (
    audio_packet_manifest,
    preserve_original_audio,
)


def video_with_aac():
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="mp4") as container:
        video = container.add_stream("libx264", rate=24)
        video.width = video.height = 64
        video.pix_fmt = "yuv420p"
        audio = container.add_stream("aac", rate=48000)
        audio.layout = "mono"
        for index in range(24):
            frame = av.VideoFrame.from_image(Image.new("RGB", (64, 64), "red"))
            frame.pts = index
            frame.time_base = Fraction(1, 24)
            for packet in video.encode(frame):
                container.mux(packet)
        for packet in video.encode():
            container.mux(packet)
        for offset in range(0, 48000, 1024):
            size = min(1024, 48000 - offset)
            frame = av.AudioFrame(format="fltp", layout="mono", samples=size)
            frame.sample_rate = 48000
            frame.pts = offset
            frame.time_base = Fraction(1, 48000)
            for plane in frame.planes:
                plane.update(bytes(plane.buffer_size))
            for packet in audio.encode(frame):
                container.mux(packet)
        for packet in audio.encode():
            container.mux(packet)
    return buffer.getvalue()


def test_aac_is_preserved_at_double_fps():
    source = video_with_aac()
    assert validate_video_input(source)["has_audio"] is True
    result = preserve_original_audio(source, mp4(frames=48, fps=48))
    assert validate_video_input(result) == {
        "width": 64,
        "height": 64,
        "fps": 48,
        "frames": 48,
        "has_audio": True,
    }
    assert audio_packet_manifest(result) == audio_packet_manifest(source)


def test_silent_source_returns_verified_silent_video():
    source = mp4(frames=24, fps=24)
    processed = mp4(frames=48, fps=48)
    assert preserve_original_audio(source, processed) == processed


def test_reject_wrong_duration_and_preexisting_audio():
    source = video_with_aac()
    with pytest.raises(ValueError):
        preserve_original_audio(source, mp4(frames=5, fps=24))
    with pytest.raises(ValueError):
        preserve_original_audio(source, source)
