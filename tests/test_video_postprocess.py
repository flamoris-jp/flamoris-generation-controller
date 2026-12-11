"""Synthetic geometry and frame contracts; no model or production media."""

from fractions import Fraction

import pytest
from PIL import Image

from flamoris_generation_controller.video_postprocess import (
    Clip,
    finish_rife_frames,
    pad_rife_frame,
    rife_plan,
    seedvr2_output,
    verify_seedvr2_frames,
)


def test_four_second_1080p_rife_preserves_duration():
    source = Clip(1920, 1080, 24, 96)
    plan = rife_plan(source)
    assert (plan.padded_width, plan.padded_height) == (1920, 1088)
    assert plan.provider_frames == 191
    assert plan.output == Clip(1920, 1080, 48, 192)
    assert plan.output.duration == source.duration == Fraction(4)


def test_padding_replicates_edges_and_finish_crops_and_holds():
    source = Clip(66, 68, 24, 2)
    plan = rife_plan(source)
    frame = Image.new("RGB", (66, 68), "red")
    frame.putpixel((65, 67), (0, 255, 0))
    padded = pad_rife_frame(frame, plan)
    assert padded.size == (128, 128)
    assert padded.getpixel((127, 127)) == (0, 255, 0)
    assert padded.crop((0, 0, 66, 68)).tobytes() == frame.tobytes()
    intermediate = Image.new("RGB", padded.size, "white")
    final = Image.new("RGB", padded.size, "blue")
    output = list(finish_rife_frames([padded, intermediate, final], plan))
    assert len(output) == 4
    assert output[0].tobytes() == frame.tobytes()
    assert output[1].getpixel((0, 0)) == (255, 255, 255)
    assert output[-2].tobytes() == output[-1].tobytes()
    assert output[-1] is not output[-2]


@pytest.mark.parametrize("count", [2, 4])
def test_incomplete_or_extra_rife_frames_fail(count):
    plan = rife_plan(Clip(64, 64, 24, 2))
    frames = [Image.new("RGB", (64, 64))] * count
    with pytest.raises(ValueError):
        list(finish_rife_frames(frames, plan))


def test_seedvr2_keeps_frame_count_rate_and_aspect():
    source = Clip(1280, 720, 24, 96)
    assert seedvr2_output(source, 1920, 1080) == Clip(1920, 1080, 24, 96)
    portrait = Clip(720, 1280, 24, 96)
    assert seedvr2_output(portrait, 1080, 1920) == Clip(1080, 1920, 24, 96)
    with pytest.raises(ValueError):
        seedvr2_output(source, 1920, 1000)


def test_seedvr2_frame_geometry_and_count():
    output = Clip(128, 128, 24, 2)
    frame = Image.new("RGB", (128, 128))
    assert list(verify_seedvr2_frames([frame, frame], output)) == [frame, frame]
    for frames in ([frame], [frame, frame, frame], [frame, Image.new("RGB", (64, 64))]):
        with pytest.raises(ValueError):
            list(verify_seedvr2_frames(frames, output))


@pytest.mark.parametrize(
    "args",
    [
        (1920, 1081, 24, 96),
        (1920, 1920, 24, 96),
        (64, 64, 24, 241),
        (64, 64, 49, 96),
        (64, 64, True, 1),
    ],
)
def test_invalid_clip(args):
    with pytest.raises(ValueError):
        Clip(*args)


def test_rife_rejects_one_frame_or_high_fps():
    for clip in (Clip(64, 64, 24, 1), Clip(64, 64, 25, 2)):
        with pytest.raises(ValueError):
            rife_plan(clip)
