"""Strict bounded MP4 intake for later video postprocessing adapters.

Decode from private bytes only. This does not make any provider accept video.
"""

import io
from fractions import Fraction

import av

from .video_postprocess import Clip

MAX_VIDEO_INPUT_BYTES = 64 * 1024**2
MAX_AUDIO_SECONDS = Fraction(41, 4)
MAX_AUDIO_DRIFT = Fraction(1, 8)
SUPPORTED_AUDIO_RATES = {16000, 22050, 24000, 32000, 44100, 48000}


def _duration(stream):
    if stream.duration is None or stream.time_base is None:
        raise ValueError("MP4 stream must declare a duration")
    value = stream.duration * stream.time_base
    if not 0 < value <= MAX_AUDIO_SECONDS:
        raise ValueError("MP4 stream exceeds the duration bound")
    return value


def validate_video_input(data):
    """Validate one CFR H.264 stream and, optionally, bounded AAC mono/stereo."""
    if (
        not isinstance(data, bytes)
        or not 12 <= len(data) <= MAX_VIDEO_INPUT_BYTES
        or data[4:8] != b"ftyp"
        or not any(brand in data[8:64] for brand in (b"mp4", b"isom"))
    ):
        raise ValueError("Expected a bounded MP4 file")
    try:
        with av.open(io.BytesIO(data), mode="r", format="mov") as container:
            video = list(container.streams.video)
            audio = list(container.streams.audio)
            if len(video) != 1 or len(audio) > 1 or len(container.streams) != 1 + len(audio):
                raise ValueError("MP4 requires one video and at most one audio stream")
            stream = video[0]
            if (
                stream.codec_context.name != "h264"
                or stream.average_rate is None
                or stream.average_rate.denominator != 1
            ):
                raise ValueError("MP4 requires H.264 at integer constant frame rate")
            fps = int(stream.average_rate)
            duration = _duration(stream)
            frames = duration * fps
            if frames.denominator != 1:
                raise ValueError("MP4 duration is not on the constant frame grid")
            clip = Clip(stream.width, stream.height, fps, int(frames))
            if stream.frames not in (0, clip.frames):
                raise ValueError("MP4 frame metadata disagrees with duration")
            sound = audio[0] if audio else None
            if sound is not None:
                if (
                    sound.codec_context.name != "aac"
                    or sound.codec_context.sample_rate not in SUPPORTED_AUDIO_RATES
                    or sound.codec_context.channels not in (1, 2)
                    or abs(_duration(sound) - clip.duration) > MAX_AUDIO_DRIFT
                ):
                    raise ValueError("MP4 requires bounded AAC audio aligned with video")
            # Decode bounded media without retaining a frame list.
            count = samples = 0
            for packet in container.demux(*([stream, sound] if sound is not None else [stream])):
                for frame in packet.decode():
                    if packet.stream.index == stream.index:
                        count += 1
                        if (
                            count > clip.frames
                            or (frame.width, frame.height) != (clip.width, clip.height)
                            or frame.pts is None
                            or frame.time_base is None
                            or abs(frame.pts * frame.time_base - Fraction(count - 1, fps))
                            > Fraction(1, 1000)
                        ):
                            raise ValueError("MP4 frame count, size or timestamps are invalid")
                    elif sound is not None and packet.stream.index == sound.index:
                        samples += frame.samples
                        if (
                            frame.sample_rate != sound.codec_context.sample_rate
                            or len(frame.layout.channels) != sound.codec_context.channels
                            or samples > MAX_AUDIO_SECONDS * frame.sample_rate
                        ):
                            raise ValueError("MP4 decoded audio exceeds its bounds")
                    else:
                        raise ValueError("Unexpected decoded MP4 stream")
            if count != clip.frames:
                raise ValueError("MP4 is truncated or has an unexpected frame count")
            if sound is not None and (
                not samples
                or abs(Fraction(samples, sound.codec_context.sample_rate) - clip.duration)
                > MAX_AUDIO_DRIFT
            ):
                raise ValueError("MP4 decoded audio is incomplete or misaligned")
            return {
                "width": clip.width,
                "height": clip.height,
                "fps": clip.fps,
                "frames": clip.frames,
                "has_audio": sound is not None,
            }
    except av.error.FFmpegError:
        raise ValueError("MP4 input could not be decoded") from None
