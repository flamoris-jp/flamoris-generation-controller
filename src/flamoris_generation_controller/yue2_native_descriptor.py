"""Studio-facing control specification, isolated from shared dispatch/catalogs.

This is a preparation descriptor, not an enabled workflow descriptor. Studio must
not expose submission until a matched registered recipe/authority exists.
"""

from typing import Literal, get_args

from .yue2_native_graph import NativeYuE2Policy
from .yue2_native_parameters import NativeYuE2Parameters


# Explicit upstream source contracts; installed nodes and weights still require approval.
NativeYuE2SourceRevision = Literal[
    "c21722a1c0b596629d055ac5f55490f42859ecdb",
    "c194dd00cd42aa18d9dbf27d977bf6b85d9ea565",
]
NATIVE_YUE2_SOURCE_REVISIONS = get_args(NativeYuE2SourceRevision)


def native_yue2_controls(policy: NativeYuE2Policy) -> dict:
    schema = NativeYuE2Parameters.model_json_schema()
    controls = []

    def visit(properties, required, prefix=()):
        for name, spec in properties.items():
            path = (*prefix, name)
            if "$ref" in spec:
                nested = schema["$defs"][spec["$ref"].rsplit("/", 1)[1]]
                visit(nested["properties"], nested.get("required", []), path)
                continue
            control = {
                "path": list(path),
                "group": prefix[0] if prefix else "request",
                "required": name in required,
                "schema": {key: value for key, value in spec.items() if key != "title"},
            }
            if name in {"style", "lyrics", "abc"}:
                control["max_bytes"] = {"style": 4096, "lyrics": 16384, "abc": 131072}[name]
                control["multiline"] = True
            if path == ("abc",):
                control["visible_when"] = {"score_source": "provided"}
            if prefix == ("composition",):
                control["visible_when"] = {"score_source": "generate"}
            if path == ("semantic", "max_duration"):
                control["schema"]["maximum"] = policy.max_duration
                control["schema"]["default"] = min(spec["default"], policy.max_duration)
            if path == ("acoustic", "steps"):
                control["schema"]["maximum"] = policy.max_steps
                control["schema"]["default"] = min(spec["default"], policy.max_steps)
            for field, catalog in (
                ("sampler_name", policy.approved_samplers),
                ("scheduler", policy.approved_schedulers),
            ):
                if path == ("acoustic", field):
                    control["schema"]["enum"] = sorted(catalog)
                    if spec["default"] not in catalog:
                        raise ValueError("Native music default is not approved")
            controls.append(control)

    visit(schema["properties"], schema.get("required", []))
    return {
        "contract": "yue2-native-controls-v1",
        "status": "source-only",
        "submittable": False,
        "groups": ["request", "composition", "semantic", "acoustic"],
        "controls": controls,
        "automatic_cfg": {"with_score": 1.0, "without_score": 1.01},
        "seed_policy": "three-explicit-browser-safe-integers",
    }
