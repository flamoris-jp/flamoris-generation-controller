"""Pure YuE2 API graph fragments; no registration, submission or filesystem effects.

Topology follows the official text-to-music template. An authority-owned adapter
must qualify installed nodes/models and attach approved output nodes separately.
These fragments alone are deliberately not executable output graphs.
"""

from dataclasses import dataclass
from typing import Literal

from pydantic import Field, field_validator

from .yue2_native_parameters import NativeYuE2Parameters, _Parameters


class NativeYuE2Policy(_Parameters):
    """Trusted operator input, never populated from a browser request."""

    max_duration: float = Field(ge=0.04, le=900, strict=True, allow_inf_nan=False)
    max_steps: int = Field(ge=1, le=10000, strict=True)
    approved_samplers: frozenset[str]
    approved_schedulers: frozenset[str]
    approved_checkpoints: frozenset[str]

    @field_validator("approved_samplers", "approved_schedulers", "approved_checkpoints")
    @classmethod
    def nonempty_catalog(cls, value):
        if not value or any(not item or len(item) > 256 for item in value):
            raise ValueError("Music approval catalog must contain bounded names")
        return value

    def parameter_limits(self) -> dict:
        return self.model_dump(exclude={"approved_checkpoints"})


@dataclass(frozen=True)
class NativeYuE2Fragment:
    """Returned ports are internal links, not downloadable artifact promises."""

    graph: dict
    audio: tuple[str, int] | None
    abc: tuple[str, int] | str


def build_native_yue2_fragment(
    request: NativeYuE2Parameters,
    *,
    checkpoint: str,
    policy: NativeYuE2Policy,
    operation: Literal["compose", "generate"] = "generate",
) -> NativeYuE2Fragment:
    """Build fresh fixed node IDs/links; resolve no seeds and execute nothing.

    Composition-only deliberately validates no unused sampling budget. Generate
    supports generated, supplied/edited and absent scores. No persisted semantic
    conditioning port is promised: acoustic-only replay needs a separate retained
    conditioning contract before it can be a standalone operation.
    """
    if operation not in {"compose", "generate"}:
        raise ValueError("Unsupported native music operation")
    if checkpoint not in policy.approved_checkpoints:
        raise ValueError("Music checkpoint is not approved")
    if operation == "compose" and request.score_source != "generate":
        raise ValueError("Composition requires generated score mode")

    graph = {"1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": checkpoint}}}
    abc: tuple[str, int] | str = request.abc
    common = {"style": request.style, "lyrics": request.lyrics, "mode": request.mode}
    if request.score_source == "generate":
        graph["2"] = {
            "class_type": "YuE2GenerateABC",
            "inputs": {"clip": ["1", 1], **common, **request.composition.model_dump()},
        }
        abc = ("2", 0)
    if operation == "compose":
        return NativeYuE2Fragment(graph=graph, audio=None, abc=abc)

    values = request.node_parameters(**policy.parameter_limits())
    graph.update(
        {
            "3": {
                "class_type": "YuE2GenerateMusic",
                "inputs": {
                    **values["semantic"],
                    "clip": ["1", 1],
                    "abc": list(abc) if isinstance(abc, tuple) else abc,
                },
            },
            "4": {
                "class_type": "EmptyYuE2LatentAudio",
                "inputs": {"seconds": ["3", 1], "batch_size": 1},
            },
            "5": {
                "class_type": "ConditioningZeroOut",
                "inputs": {"conditioning": ["3", 0]},
            },
            "6": {
                "class_type": "KSampler",
                "inputs": {
                    **values["acoustic"],
                    "model": ["1", 0],
                    "positive": ["3", 0],
                    "negative": ["5", 0],
                    "latent_image": ["4", 0],
                },
            },
            "7": {
                "class_type": "VAEDecodeAudio",
                "inputs": {"samples": ["6", 0], "vae": ["1", 2]},
            },
        }
    )
    return NativeYuE2Fragment(graph=graph, audio=("7", 0), abc=abc)
