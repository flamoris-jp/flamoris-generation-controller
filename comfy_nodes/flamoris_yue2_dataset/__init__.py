"""Install as a ComfyUI custom node. Read only Controller-staged acoustic windows."""

import hashlib
import json
import os
import re
from pathlib import Path


def checked(path, digest, limit):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError("Invalid staged file")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Stage changed")
    return raw


class YuE2Dataset:
    RETURN_TYPES = ("LATENT", "CONDITIONING")
    FUNCTION = "encode"
    CATEGORY = "training/audio"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "job": ("STRING",),
                "digest": ("STRING",),
            }
        }

    def encode(self, clip, vae, job, digest):
        import comfy.model_management as mm
        import torch
        from comfy.text_encoders.yue2 import ABC_END, MUSIC_START

        if not re.fullmatch("[a-f0-9]{32}", job) or not re.fullmatch("[a-f0-9]{64}", digest):
            raise ValueError("Invalid stage key")
        folder = Path(os.environ["FLAMORIS_YUE2_TRAIN_STAGE"]) / job
        if not folder.is_absolute() or folder.is_symlink():
            raise ValueError("Invalid stage folder")
        data = json.loads(checked(folder / "dataset.json", digest, 16 * 1024**2))
        seconds = data["seconds"]
        if not 2 <= seconds <= 20 or not 1 <= len(data["rows"]) <= 100:
            raise ValueError("Invalid dataset bounds")
        if vae.audio_sample_rate != 48000 or vae.downscale_ratio != 1920:
            raise ValueError("Expected YuE2 VAE")
        samples = []
        for i, row in enumerate(data["rows"]):
            mm.throw_exception_if_processing_interrupted()
            raw = checked(folder / f"{i}.pcm", row["sha256"], seconds * 48000 * 4)
            wave = torch.frombuffer(bytearray(raw), dtype=torch.int16).reshape(
                1, seconds * 48000, 2
            )
            z = vae.encode(wave.float() / 32768).cpu()
            if tuple(z.shape) != (1, 64, seconds * 25) or not torch.isfinite(z).all():
                raise ValueError("Invalid YuE2 audio latent")
            samples.append(z)

        # Keep only text KV. Generated semantic tokens would describe a different performance.
        conditions = []
        encoder = clip.cond_stage_model
        budget = 0
        for row in data["rows"]:
            mm.throw_exception_if_processing_interrupted()
            tokens = clip.tokenize(
                row.get("style", ""),
                lyrics=row.get("lyrics", ""),
                cot="off",
                max_tokens=1,
                cfg_scale=1.0,
            )
            prefix = tokens["prefix"] + [ABC_END]
            if len(prefix) > 2048:
                raise ValueError("Shorten the training text")
            clip.load_model(tokens)
            device = clip.patcher.load_device
            encoder.set_clip_options({"execution_device": device})
            dtype = torch.bfloat16 if mm.should_use_bf16(device) else torch.float32
            with mm.cuda_device_context(device):
                kv, _ = encoder._acoustic_conditioning(prefix, [MUSIC_START], dtype)
            budget += kv.numel() * kv.element_size()
            if budget > 4 * 1024**3:
                raise ValueError("Split this collection into smaller batches")
            frames = seconds * 25
            conditions.append(
                [kv.cpu(), {"yue2_chunks": ((0, frames, 0, kv.shape[1]),), "yue2_frames": frames}]
            )
        return (
            {"samples": torch.cat(samples), "type": "audio", "downscale_ratio_temporal": 1920},
            conditions,
        )


NODE_CLASS_MAPPINGS = {"FlamorisYuE2Dataset": YuE2Dataset}
