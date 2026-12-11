"""Bounded media geometry and frame handling for future video postprocessing.

No job, storage, model selection, inference, muxing or provider authority here.
Callers must authenticate and fully verify media before constructing Clip.
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from fractions import Fraction

from PIL import Image


@dataclass(frozen=True)
class Clip:
    width: int
    height: int
    fps: int
    frames: int

    def __post_init__(self):
        if (
            any(type(v) is not int for v in (self.width, self.height, self.fps, self.frames))
            or not 64 <= self.width <= 1920
            or not 64 <= self.height <= 1920
            or self.width % 2
            or self.height % 2
            or self.width * self.height > 1920 * 1080
            or not 1 <= self.fps <= 48
            or not 1 <= self.frames <= 480
            or self.duration > 10
        ):
            raise ValueError("Postprocessing clip exceeds initial constant-frame-rate bounds")

    @property
    def duration(self):
        return Fraction(self.frames, self.fps)


@dataclass(frozen=True)
class RifePlan:
    source: Clip
    output: Clip
    padded_width: int
    padded_height: int
    provider_frames: int


def rife_plan(source: Clip) -> RifePlan:
    """Initial RIFE 4.26 profile: double FPS, retain duration, no spatial scaling."""
    if source.frames < 2 or source.fps > 24:
        raise ValueError("RIFE requires 2 or more frames and at most 24 source FPS")
    return RifePlan(
        source=source,
        output=Clip(source.width, source.height, source.fps * 2, source.frames * 2),
        padded_width=(source.width + 63) // 64 * 64,
        padded_height=(source.height + 63) // 64 * 64,
        provider_frames=2 * source.frames - 1,
    )


def seedvr2_output(source: Clip, width: int, height: int) -> Clip:
    """Initial enlargement only; keep aspect ratio, original CFR and frame count."""
    output = Clip(width, height, source.fps, source.frames)
    if (
        not source.width < width <= 4 * source.width
        or not source.height < height <= 4 * source.height
        or width * source.height != height * source.width
    ):
        raise ValueError("SeedVR2 target must be a proportional enlargement up to 4x")
    return output


def _require_frame(frame: Image.Image, width: int, height: int):
    if not isinstance(frame, Image.Image) or frame.mode != "RGB" or frame.size != (width, height):
        raise ValueError("Postprocessing requires exact-size RGB frames")


def pad_rife_frame(frame: Image.Image, plan: RifePlan) -> Image.Image:
    """Extend the right/bottom edges by replication, without changing original pixels."""
    w, h = plan.source.width, plan.source.height
    _require_frame(frame, w, h)
    pw, ph = plan.padded_width, plan.padded_height
    padded = Image.new("RGB", (pw, ph))
    padded.paste(frame)
    if pw > w:
        edge = frame.crop((w - 1, 0, w, h))
        padded.paste(edge.resize((pw - w, h), Image.Resampling.NEAREST), (w, 0))
    if ph > h:
        edge = padded.crop((0, h - 1, pw, h))
        padded.paste(edge.resize((pw, ph - h), Image.Resampling.NEAREST), (0, h))
    return padded


def finish_rife_frames(frames: Iterable[Image.Image], plan: RifePlan) -> Iterator[Image.Image]:
    """Stream the exact provider sequence, crop, then hold the last frame once.

    The consumer must write privately and publish only after exhaustion and media
    verification. An exception after yielding frames invalidates the whole output.
    Input frame order must already be verified against provider-owned metadata.
    """
    count = 0
    last = None
    for frame in frames:
        count += 1
        if count > plan.provider_frames:
            raise ValueError("Unexpected extra RIFE frames")
        _require_frame(frame, plan.padded_width, plan.padded_height)
        last = frame.crop((0, 0, plan.source.width, plan.source.height))
        yield last.copy()
    if count != plan.provider_frames or last is None:
        raise ValueError("Incomplete RIFE provider sequence")
    yield last.copy()


def verify_seedvr2_frames(frames: Iterable[Image.Image], output: Clip) -> Iterator[Image.Image]:
    """Validate geometry/count, not aesthetic fidelity or provider frame identity."""
    count = 0
    for frame in frames:
        count += 1
        if count > output.frames:
            raise ValueError("Unexpected extra SeedVR2 frames")
        _require_frame(frame, output.width, output.height)
        yield frame
    if count != output.frames:
        raise ValueError("Incomplete SeedVR2 provider sequence")
