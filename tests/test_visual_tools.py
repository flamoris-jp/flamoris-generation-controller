import io

import av
import pytest
from PIL import Image

from flamoris_generation_controller.nano import NanoParameters
from flamoris_generation_controller.omni import (
    OmniParameters,
    OmniProvider,
    remux,
    validate_mp4,
)


def options(mode, count, **kw):
    return OmniParameters(
        mode=mode,
        prompt="Pan",
        resolution="360p",
        duration=3,
        accept_google_charge=True,
        references=[f"{i:032x}" for i in range(count)],
        **kw,
    )


def test_visual_roles_and_old_contract():
    assert "silent" not in options("text", 0).model_dump()
    assert "mask_edit" not in NanoParameters(prompt="a", accept_google_charge=True).model_dump()
    with pytest.raises(ValueError):
        NanoParameters(prompt="a", accept_google_charge=True, mask_edit=True)
    with pytest.raises(ValueError):
        options("edit", 2)
    with pytest.raises(ValueError):
        options("storyboard", 1)
    p = options("motion", 3)
    types = OmniProvider.input_types(
        {"reference_0": "a", "reference_1": "b", "reference_2": "c"}, p
    )
    assert types["reference_2"] == {"video/mp4"}
    assert "video/mp4" not in types["reference_0"]
    for mode, count in [("extend", 1), ("edit", 1), ("storyboard", 4), ("motion", 2)]:
        body = OmniProvider.body([{}, {"type": "video"}], options(mode, count, silent=True))
        assert not body["store"]
        assert "silent" in body["input"][-1]["text"]


def movie(n):
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as target:
        video = target.add_stream("libx264", rate=24)
        video.width, video.height = 640, 360
        video.pix_fmt = "yuv420p"
        sound = target.add_stream("aac", rate=48000)
        sound.layout = "mono"
        for _ in range(n):
            target.mux(video.encode(av.VideoFrame.from_image(Image.new("RGB", (640, 360)))))
            f = av.AudioFrame(format="s16", layout="mono", samples=2000)
            f.sample_rate = 48000
            f.planes[0].update(bytes(f.planes[0].buffer_size))
            target.mux(sound.encode(f))
        target.mux(video.encode())
        target.mux(sound.encode())
    return buf.getvalue()


def test_reference_and_silent_remux():
    data = movie(72)
    p = options("motion", 1)
    result = OmniProvider.encode_input(data, "video/mp4", p)[2]
    validate_mp4(result, p)
    with av.open(io.BytesIO(result)) as container:
        assert not container.streams.audio
    with av.open(io.BytesIO(remux(data, False))) as container:
        assert len(container.streams.audio) == 1
    with pytest.raises(ValueError):
        OmniProvider.encode_input(movie(96), "video/mp4", p)
    validate_mp4(movie(144), options("extend", 1))
