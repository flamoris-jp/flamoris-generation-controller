import copy

import pytest
from pydantic import ValidationError

from flamoris_generation_controller.yue2_native_graph import (
    NativeYuE2Policy,
    build_native_yue2_fragment,
)
from flamoris_generation_controller.yue2_native_parameters import NativeYuE2Parameters

POLICY = NativeYuE2Policy(
    max_duration=120,
    max_steps=64,
    approved_samplers=frozenset({"dpm_2"}),
    approved_schedulers=frozenset({"sgm_uniform"}),
    approved_checkpoints=frozenset({"synthetic-yue2.safetensors"}),
)


def build(request, **kwargs):
    return build_native_yue2_fragment(
        request, checkpoint="synthetic-yue2.safetensors", policy=POLICY, **kwargs
    )


# Synthetic port fixture transcribed from upstream node definitions/template;
# it attests source topology only, never installed node compatibility.
PORTS = {
    "CheckpointLoaderSimple": ({}, ("MODEL", "CLIP", "VAE")),
    "YuE2GenerateABC": ({"clip": "CLIP"}, ("STRING",)),
    "YuE2GenerateMusic": ({"clip": "CLIP", "abc": "STRING"}, ("CONDITIONING", "FLOAT")),
    "EmptyYuE2LatentAudio": ({"seconds": "FLOAT"}, ("LATENT",)),
    "ConditioningZeroOut": ({"conditioning": "CONDITIONING"}, ("CONDITIONING",)),
    "KSampler": (
        {
            "model": "MODEL",
            "positive": "CONDITIONING",
            "negative": "CONDITIONING",
            "latent_image": "LATENT",
        },
        ("LATENT",),
    ),
    "VAEDecodeAudio": ({"samples": "LATENT", "vae": "VAE"}, ("AUDIO",)),
}


@pytest.mark.parametrize("score_source", ["generate", "provided", "off"])
def test_fixed_topology_links_are_typed_and_acyclic(score_source):
    abc = "X:1\nK:C\nCDEF|" if score_source == "provided" else ""
    result = build(NativeYuE2Parameters(style="folk", score_source=score_source, abc=abc))
    graph = result.graph
    visited = set()

    def visit(node_id):
        if node_id in visited:
            return
        node = graph[node_id]
        for field, value in node["inputs"].items():
            if isinstance(value, list):
                source_id, port = value
                assert int(source_id) < int(node_id)
                source_type = graph[source_id]["class_type"]
                assert PORTS[source_type][1][port] == PORTS[node["class_type"]][0][field]
                visit(source_id)
        visited.add(node_id)

    visit(result.audio[0])
    assert visited == set(graph)  # No detached composition in provided/off mode.
    assert graph["4"]["inputs"] == {"seconds": ["3", 1], "batch_size": 1}
    assert graph["3"]["inputs"]["max_duration"] == 30
    assert ("2" in graph) == (score_source == "generate")
    assert graph["3"]["inputs"]["abc"] == (["2", 0] if score_source == "generate" else abc)


def test_composition_runs_without_semantic_or_acoustic_work():
    request = NativeYuE2Parameters.model_validate(
        {"style": "folk", "semantic": {"max_duration": 900}, "acoustic": {"steps": 1000}}
    )
    result = build(request, operation="compose")
    assert set(result.graph) == {"1", "2"}
    assert result.audio is None
    assert result.abc == ("2", 0)
    with pytest.raises(ValueError):
        build(request)  # Unused stage budgets are still enforced for generation.


def test_stage_controls_are_independent_and_builds_do_not_share_mutable_state():
    request = NativeYuE2Parameters.model_validate(
        {"style": "folk", "composition": {"seed": 11}, "semantic": {"seed": 22}}
    )
    first = build(request)
    changed = NativeYuE2Parameters.model_validate(
        {**request.model_dump(), "acoustic": {"seed": 33, "steps": 48}}
    )
    second = build(changed)
    for node_id in set(first.graph) - {"6"}:
        assert first.graph[node_id] == second.graph[node_id]
    assert [second.graph[n]["inputs"]["seed"] for n in ("2", "3", "6")] == [11, 22, 33]
    baseline = copy.deepcopy(second.graph)
    first.graph["1"]["inputs"]["ckpt_name"] = "mutated"
    assert build(changed).graph == baseline == second.graph


@pytest.mark.parametrize("operation", ["synthesize", "transcribe", "separate", ""])
def test_unimplemented_standalone_operations_are_not_accepted(operation):
    with pytest.raises(ValueError):
        build(NativeYuE2Parameters(style="folk"), operation=operation)


def test_unapproved_checkpoint_and_invalid_composition_route_are_rejected():
    request = NativeYuE2Parameters(style="folk")
    with pytest.raises(ValueError):
        build_native_yue2_fragment(request, checkpoint="arbitrary", policy=POLICY)
    with pytest.raises(ValueError):
        build(NativeYuE2Parameters(style="folk", score_source="off"), operation="compose")


@pytest.mark.parametrize(
    "changes",
    [
        {"max_duration": float("nan")},
        {"max_duration": True},
        {"max_steps": True},
        {"max_steps": 32.5},
        {"approved_samplers": []},
        {"approved_checkpoints": [""]},
    ],
)
def test_invalid_operator_policy_fails_closed(changes):
    with pytest.raises(ValidationError):
        NativeYuE2Policy.model_validate({**POLICY.model_dump(), **changes})
