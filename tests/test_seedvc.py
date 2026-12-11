"""Synthetic waveform fixtures, no inference or real voice data."""

import io
import wave

import pytest

from flamoris_generation_controller.seedvc import (
    SeedVCParameters,
    validate_seedvc_inputs,
    validate_seedvc_output,
)


def params(**changes):
    return SeedVCParameters.model_validate(
        {"source_audio": "a" * 32, "reference_audio": "b" * 32, **changes}
    )


def wav(rate=22050, seconds=2, channels=1):
    output = io.BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setnchannels(channels)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(b"\0\0" * int(rate * seconds) * channels)
    return output.getvalue()


def test_singing_and_speech_profiles():
    assert params().sample_rate == 22050
    singing = params(mode="singing")
    assert singing.sample_rate == 44100
    options = singing.cli_options()
    assert options[options.index("--f0-condition") + 1] == "true"
    assert options[options.index("--auto-f0-adjust") + 1] == "false"
    assert options[options.index("--semi-tone-shift") + 1] == "0"
    assert "--source" not in options and "--checkpoint" not in options


@pytest.mark.parametrize(
    "changes",
    [
        {"source_audio": "/tmp/source.wav"},
        {"reference_audio": "https://example.org/a.wav"},
        {"diffusion_steps": 101},
        {"length_adjust": 0},
        {"inference_cfg_rate": float("nan")},
        {"semi_tone_shift": 1},
        {"auto_f0_adjust": True},
        {"mode": "singing", "semi_tone_shift": 13},
        {"checkpoint": "not-caller-controlled"},
    ],
)
def test_invalid_parameters(changes):
    with pytest.raises(ValueError):
        params(**changes)


def test_audio_pair_validation():
    source, reference = validate_seedvc_inputs(wav(), wav(seconds=3))
    assert source["duration_seconds"] == 2
    assert reference["duration_seconds"] == 3
    for data in (wav(seconds=0.1), wav(seconds=26)):
        with pytest.raises(ValueError):
            validate_seedvc_inputs(wav(), data)


def test_output_validation():
    singing = params(mode="singing")
    assert validate_seedvc_output(wav(rate=44100), singing, 2)["sample_rate"] == 44100
    for data in (wav(), wav(rate=44100, seconds=1), wav(rate=44100, channels=2)):
        with pytest.raises(ValueError):
            validate_seedvc_output(data, singing, 2)
