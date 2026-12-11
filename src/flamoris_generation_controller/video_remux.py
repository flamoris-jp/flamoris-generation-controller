"""Bounded, lossless AAC remux for verified video-postprocessing results."""

import hashlib
import heapq
import io
from fractions import Fraction

import av

from .video_input import MAX_VIDEO_INPUT_BYTES, validate_video_input

MAX_PACKETS = 4096


class _BoundedBuffer(io.BytesIO):
    def write(self, data):
        if self.tell() + len(data) > MAX_VIDEO_INPUT_BYTES:
            raise ValueError("Postprocessed MP4 exceeds byte limit")
        return super().write(data)


def _packets(container, stream):
    count = 0
    for packet in container.demux(stream):
        if not packet.size:
            continue
        count += 1
        if (
            count > MAX_PACKETS
            or packet.dts is None
            or packet.pts is None
            or packet.time_base is None
        ):
            raise ValueError("MP4 packet timeline exceeds bounded remux contract")
        yield packet


def _timestamp(packet, value):
    return Fraction(value) * packet.time_base


def audio_packet_manifest(data):
    """Hash ordered AAC packets and their rational presentation/decode timelines."""
    with av.open(io.BytesIO(data), mode="r", format="mov") as container:
        audio = list(container.streams.audio)
        if len(audio) != 1 or audio[0].codec_context.name != "aac":
            raise ValueError("Exactly one AAC stream is required")
        manifest = []
        for packet in _packets(container, audio[0]):
            manifest.append(
                (
                    hashlib.sha256(bytes(packet)).hexdigest(),
                    _timestamp(packet, packet.pts),
                    _timestamp(packet, packet.dts),
                    _timestamp(packet, packet.duration),
                )
            )
        if not manifest:
            raise ValueError("AAC stream has no packets")
        return tuple(manifest)


def preserve_original_audio(source, processed):
    """Copy AAC packets without re-encoding; publish bytes only after revalidation.

    Source and processed clips must have identical duration, even if geometry
    and FPS differ. The processed clip must be silent. No external paths, arbitrary
    codecs, output publication, provider calls or job lifecycle are provided here.
    """
    source_meta = validate_video_input(source)
    processed_meta = validate_video_input(processed)
    source_duration = Fraction(source_meta["frames"], source_meta["fps"])
    target_duration = Fraction(processed_meta["frames"], processed_meta["fps"])
    if source_duration != target_duration or processed_meta["has_audio"]:
        raise ValueError("Processed clip must be silent and preserve source duration")
    if not source_meta["has_audio"]:
        return processed

    original = audio_packet_manifest(source)
    buffer = _BoundedBuffer()
    try:
        with (
            av.open(io.BytesIO(source), mode="r", format="mov") as original_container,
            av.open(io.BytesIO(processed), mode="r", format="mov") as video_container,
            av.open(buffer, mode="w", format="mp4") as output,
        ):
            source_audio = original_container.streams.audio[0]
            source_video = video_container.streams.video[0]
            out_video = output.add_stream_from_template(source_video)
            out_audio = output.add_stream_from_template(source_audio)

            def records(container, stream, destination):
                for packet in _packets(container, stream):
                    yield (_timestamp(packet, packet.dts), packet, destination)

            video_records = records(video_container, source_video, out_video)
            audio_records = records(original_container, source_audio, out_audio)
            for _, packet, destination in heapq.merge(
                video_records, audio_records, key=lambda item: item[0]
            ):
                packet.stream = destination
                output.mux(packet)
        result = buffer.getvalue()
        if validate_video_input(result) != {**processed_meta, "has_audio": True}:
            raise ValueError("Remuxed MP4 differs from verified processed video geometry")
        if audio_packet_manifest(result) != original:
            raise ValueError("Remux did not preserve exact AAC packets and timing")
        return result
    except av.error.FFmpegError:
        raise ValueError("Original AAC could not be preserved without re-encoding") from None
