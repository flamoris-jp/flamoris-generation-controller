import hashlib

import pytest
from pydantic import ValidationError

from flamoris_generation_controller.music_score import ABCScoreRevision
from flamoris_generation_controller.yue2_native_graph import (
    NativeYuE2Policy,
    build_native_yue2_fragment,
)
from flamoris_generation_controller.yue2_native_parameters import NativeYuE2Parameters

SCORE = "X:1\nT:試験曲\nM:4/4\nL:1/4\nK:C\nCDEF|"


def test_edit_preserves_original_and_exact_bytes_and_routes_without_recomposing():
    original = ABCScoreRevision(abc=SCORE, source="transcribed")
    edited = original.edit(SCORE.replace("CDEF", "EFGA"))
    assert original.abc == SCORE
    assert original.sha256 == hashlib.sha256(SCORE.encode()).hexdigest()
    assert edited.parent_sha256 == original.sha256
    assert edited.sha256 != original.sha256
    assert edited.source == "edited"
    request = NativeYuE2Parameters(style="folk", score_source="provided", abc=edited.abc)
    policy = NativeYuE2Policy(
        max_duration=30,
        max_steps=32,
        approved_samplers={"dpm_2"},
        approved_schedulers={"sgm_uniform"},
        approved_checkpoints={"synthetic"},
    )
    fragment = build_native_yue2_fragment(request, checkpoint="synthetic", policy=policy)
    assert "2" not in fragment.graph
    assert fragment.graph["3"]["inputs"]["abc"] == edited.abc
    assert fragment.abc == edited.abc
    with pytest.raises(ValidationError):
        edited.abc = SCORE


@pytest.mark.parametrize(
    "abc",
    ["", " ", "a" * 32769, "\ud800", "C\x00D", "C\x7fD", "%%include secret", " %%exec cmd"],
)
def test_scores_rejected_before_edit_or_regeneration(abc):
    with pytest.raises(ValidationError):
        ABCScoreRevision(abc=abc, source="provided")
    with pytest.raises(ValidationError):
        NativeYuE2Parameters(style="folk", score_source="provided", abc=abc)


def test_line_endings_are_not_silently_normalized_and_parent_digest_is_validated():
    a = ABCScoreRevision(abc=SCORE, source="generated")
    b = ABCScoreRevision(abc=SCORE.replace("\n", "\t\n"), source="provided")
    assert a.sha256 != b.sha256
    with pytest.raises(ValidationError):
        ABCScoreRevision(abc=SCORE, source="edited", parent_sha256="invalid")
