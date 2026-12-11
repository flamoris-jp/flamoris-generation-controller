"""Synthetic fixed postprocess graph and media contract tests."""

import pytest
from test_video import mp4

from flamoris_generation_controller.postprocess_comfy import (
    RifeRecipe,
    SeedVRRecipe,
    build_prompt,
    clip_from,
    finalize,
    target_clip,
)
from flamoris_generation_controller.video_postprocess import Clip


def test_rife_graph_and_duration():
    recipe = RifeRecipe(parameters={"source_video": "a" * 32})
    source = Clip(1920, 1080, 24, 96)
    output = target_clip(recipe, source)
    graph = build_prompt(recipe, "b" * 32, source, output)
    assert graph["3"]["inputs"]["ckpt_name"] == "rife426.pth"
    assert graph["3"]["inputs"]["multiplier"] == 2
    assert graph["4"]["inputs"]["height"] == 1080
    assert graph["5"]["inputs"]["batch_index"] == 190
    assert graph["8"]["inputs"]["fps"] == 48
    assert output.frames == 192 and output.duration == source.duration
    assert "audio" not in graph["8"]["inputs"]


def test_seedvr2_graph_and_limits():
    recipe = SeedVRRecipe(parameters={"source_video": "a" * 32, "width": 1920, "height": 1080})
    source = Clip(1280, 720, 24, 96)
    output = target_clip(recipe, source)
    graph = build_prompt(recipe, "b" * 32, source, output)
    assert graph["5"]["inputs"]["color_correction"] == "wavelet"
    assert graph["5"]["inputs"]["resolution"] == 1080
    assert graph["5"]["inputs"]["batch_size"] == 5
    assert output == Clip(1920, 1080, 24, 96)
    with pytest.raises(ValueError):
        target_clip(recipe, Clip(1280, 720, 24, 97))


def test_finalize_requires_exact_result():
    source_data = mp4(frames=24, fps=24)
    source = clip_from(source_data)
    recipe = RifeRecipe(parameters={"source_video": "a" * 32})
    target = target_clip(recipe, source)
    candidate = mp4(frames=48, fps=48)
    assert finalize(source_data, candidate, source, target) == candidate
    with pytest.raises(ValueError):
        finalize(source_data, mp4(frames=47, fps=48), source, target)
