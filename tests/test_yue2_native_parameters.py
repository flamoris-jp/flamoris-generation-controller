import pytest
from pydantic import ValidationError

from flamoris_generation_controller.yue2_native_parameters import NativeYuE2Parameters

POLICY = {
    "max_duration": 120,
    "max_steps": 64,
    "approved_samplers": frozenset({"dpm_2", "euler"}),
    "approved_schedulers": frozenset({"sgm_uniform", "normal"}),
}


def test_default_stage_bindings_keep_three_independent_seeds():
    request = NativeYuE2Parameters.model_validate(
        {
            "style": "Japanese tribal metal",
            "lyrics": "[Verse]\n夜を越えて",
            "composition": {"seed": 11},
            "semantic": {"seed": 22},
            "acoustic": {"seed": 33},
        }
    )
    stages = request.node_parameters(**POLICY)
    assert stages["composition"]["seed"] == 11
    assert stages["composition"]["max_abc_tokens"] == 8192
    assert stages["semantic"]["seed"] == 22
    assert stages["semantic"]["cfg_scale"] == 1.0
    assert "abc" not in stages["semantic"]  # The trusted graph supplies the link.
    assert stages["acoustic"]["seed"] == 33
    assert stages["acoustic"]["steps"] == 32
    assert stages["acoustic"]["sampler_name"] == "dpm_2"
    assert stages["semantic"]["lyrics"] == stages["composition"]["lyrics"]


def test_provided_score_skips_composition_and_preserves_text():
    score = "X:1\nM:4/4\nK:C\nC D E F|"
    request = NativeYuE2Parameters(style="folk", score_source="provided", abc=score)
    stages = request.node_parameters(**POLICY)
    assert "composition" not in stages
    assert stages["semantic"]["abc"] == score
    assert stages["semantic"]["mode"] == "full"


def test_direct_generation_uses_empty_score_and_mode_specific_guidance():
    request = NativeYuE2Parameters(style="folk", score_source="off")
    stages = request.node_parameters(**POLICY)
    assert "composition" not in stages
    assert stages["semantic"]["abc"] == ""
    assert stages["semantic"]["cfg_scale"] == 1.01
    override = NativeYuE2Parameters.model_validate(
        {"style": "folk", "score_source": "off", "semantic": {"cfg_scale": 0.0}}
    )
    assert override.node_parameters(**POLICY)["semantic"]["cfg_scale"] == 0.0


@pytest.mark.parametrize(
    "changes",
    [
        {"style": " "},
        {"style": "x" * 1025},
        {"lyrics": "a\x00b"},
        {"lyrics": "\ud800"},
        {"abc": "X:1"},
        {"score_source": "provided", "abc": " "},
        {"score_source": "off", "abc": "X:1"},
        {"mode": "off"},
        {"composition": {"top_p": float("nan")}},
        {"composition": {"seed": True}},
        {"semantic": {"seed": 2**53}},
        {"semantic": {"max_duration": 901}},
        {"acoustic": {"steps": 1.5}},
        {"acoustic": {"denoise": -0.1}},
        {"node_id": "arbitrary"},
    ],
)
def test_invalid_request_fails_closed(changes):
    with pytest.raises(ValidationError):
        NativeYuE2Parameters.model_validate({"style": "folk", **changes})


@pytest.mark.parametrize(
    "changes",
    [
        {"semantic": {"max_duration": 121}},
        {"acoustic": {"steps": 65}},
        {"acoustic": {"sampler_name": "not-approved"}},
        {"acoustic": {"scheduler": "not-approved"}},
    ],
)
def test_valid_upstream_values_still_require_operator_approval(changes):
    request = NativeYuE2Parameters.model_validate({"style": "folk", **changes})
    with pytest.raises(ValueError):
        request.node_parameters(**POLICY)


def test_expanded_duration_is_explicit_not_silently_clamped():
    request = NativeYuE2Parameters.model_validate(
        {"style": "folk", "semantic": {"max_duration": 360}}
    )
    stages = request.node_parameters(**{**POLICY, "max_duration": 360})
    assert stages["semantic"]["max_duration"] == 360


@pytest.mark.parametrize(
    "limits", [{"max_duration": True}, {"max_steps": True}, {"max_steps": 32.5}]
)
def test_operator_limits_are_not_coerced(limits):
    with pytest.raises(ValueError):
        NativeYuE2Parameters(style="folk").node_parameters(**{**POLICY, **limits})
