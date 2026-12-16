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
        assert body["store"] is True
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


def test_split_png_layers():
    import base64
    import json

    from flamoris_generation_controller.nano import NanoProvider, decode_response

    params = NanoParameters(
        prompt="Split", references=["a" * 32], layers=True, accept_google_charge=True
    )
    expected = NanoProvider.body([{"type": "text"}, {"type": "image"}], params)
    assert expected["input"][0]["type"] == "image"
    assert "background" not in expected["response_format"]

    def part(width):
        buf = io.BytesIO()
        Image.new("RGBA", (width, 16)).save(buf, format="PNG")
        return dict(
            type="image", mime_type="image/png", data=base64.b64encode(buf.getvalue()).decode()
        )

    def response(sizes):
        return json.dumps(
            dict(
                status="completed",
                steps=[dict(type="model_output", content=[part(width)]) for width in sizes],
            )
        )

    assert len(decode_response(response([16] * 3), False, True)) == 3
    for sizes in ([16], [16, 16, 15], [16] * 7):
        with pytest.raises(ValueError):
            decode_response(response(sizes), False, True)


def test_layer_transport_and_recovery(tmp_path):
    import asyncio
    import base64
    from types import SimpleNamespace

    import httpx
    from pydantic import SecretStr

    from flamoris_generation_controller.nano import NanoProvider

    def respond(request):
        outputs = []
        for color in ("black", "red", "blue"):
            buf = io.BytesIO()
            Image.new("RGBA", (32, 16), color).save(buf, format="PNG")
            outputs.append(
                {
                    "type": "image",
                    "mime_type": "image/png",
                    "data": base64.b64encode(buf.getvalue()).decode(),
                }
            )
        return httpx.Response(
            200,
            json={"status": "completed", "steps": [{"type": "model_output", "content": outputs}]},
        )

    async def run():
        settings = SimpleNamespace(
            output_dir=tmp_path,
            nano_monthly_calls=1,
            nano_key_file=None,
            nano_api_key=SecretStr("synthetic"),
        )
        instance = NanoProvider(settings, transport=httpx.MockTransport(respond))
        p = NanoParameters(
            prompt="split", layers=True, references=["a" * 32], accept_google_charge=True
        )
        result = await instance.generate("b" * 32, [{"type": "text"}, {"type": "image"}], p)
        assert len(result.outputs) == 3
        assert (await instance.inspect("b" * 32)).outputs == result.outputs
        data = await instance.materialize("b" * 32, "2")
        with Image.open(io.BytesIO(data)) as img:
            assert img.getpixel((0, 0)) == (0, 0, 255, 255)

    asyncio.run(run())
