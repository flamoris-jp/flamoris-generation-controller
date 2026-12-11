import json

import pytest

from flamoris_generation_controller.yue2_native_descriptor import native_yue2_controls
from flamoris_generation_controller.yue2_native_graph import NativeYuE2Policy
from flamoris_generation_controller.yue2_native_parameters import NativeYuE2Parameters


def policy(**changes):
    return NativeYuE2Policy(
        **{
            "max_duration": 120,
            "max_steps": 64,
            "approved_samplers": frozenset({"euler", "dpm_2"}),
            "approved_schedulers": frozenset({"sgm_uniform"}),
            "approved_checkpoints": frozenset({"private-operator-model"}),
            **changes,
        }
    )


def flatten(value, prefix=()):
    for key, item in value.items():
        if isinstance(item, dict):
            yield from flatten(item, (*prefix, key))
        else:
            yield (*prefix, key)


def test_every_request_and_stage_field_has_a_control_and_roundtrip_defaults():
    descriptor = native_yue2_controls(policy())
    controls = {tuple(c["path"]): c for c in descriptor["controls"]}
    request = NativeYuE2Parameters(style="folk")
    assert set(controls) == set(flatten(request.model_dump()))
    assert len(controls) == len(descriptor["controls"]) == 25
    payload = {}
    for path, control in controls.items():
        target = payload
        for part in path[:-1]:
            target = target.setdefault(part, {})
        target[path[-1]] = control["schema"].get("default", "folk")
    assert NativeYuE2Parameters.model_validate(payload) == request
    assert descriptor["submittable"] is False
    assert "private-operator-model" not in json.dumps(descriptor)


def test_qualified_limits_and_nullable_cfg_reach_the_ui_without_widening():
    controls = {tuple(c["path"]): c for c in native_yue2_controls(policy())["controls"]}
    assert controls[("semantic", "max_duration")]["schema"]["maximum"] == 120
    assert controls[("acoustic", "steps")]["schema"]["maximum"] == 64
    assert controls[("acoustic", "sampler_name")]["schema"]["enum"] == ["dpm_2", "euler"]
    cfg = controls[("semantic", "cfg_scale")]["schema"]
    assert cfg["default"] is None
    assert {branch["type"] for branch in cfg["anyOf"]} == {"number", "null"}
    assert controls[("abc",)]["visible_when"] == {"score_source": "provided"}
    assert controls[("composition", "seed")]["visible_when"] == {"score_source": "generate"}


def test_small_operator_limits_produce_valid_ui_defaults_and_return_fresh_objects():
    small = policy(max_duration=5, max_steps=8)
    first = native_yue2_controls(small)
    controls = {tuple(c["path"]): c for c in first["controls"]}
    assert controls[("semantic", "max_duration")]["schema"]["default"] == 5
    assert controls[("acoustic", "steps")]["schema"]["default"] == 8
    first["controls"].clear()
    assert len(native_yue2_controls(small)["controls"]) == 25


def test_unapproved_native_sampler_default_does_not_leak_to_ui():
    with pytest.raises(ValueError):
        native_yue2_controls(policy(approved_samplers=frozenset({"euler"})))
