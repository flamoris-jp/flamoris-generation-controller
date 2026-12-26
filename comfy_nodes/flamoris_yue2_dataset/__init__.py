"""Install as a ComfyUI custom node. Use staged scores or acoustic windows."""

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


def window(tokens, context, visit, rng, end):
    """Use complete prompts and rotate through start, end and interior score spans."""
    prefix = tokens["prefix"]
    score = tokens["abc_ids"]
    room = context - len(prefix)
    if not score or room < 64:
        raise ValueError("Shorten lyrics/style or increase planner context")
    last = max(0, len(score) - room)
    start = (0, last, rng.randint(0, last))[visit % 3]
    body = score[start : start + room]
    target = body + ([end] if start + len(body) == len(score) else [])
    # The first note of an interior span does not follow the prompt in the original song.
    skip = min(32, len(body) // 2) if start else 0
    return prefix + body, len(prefix) - 1 + skip, target[skip:]


def semantic_codes(folder, rows, mm):
    """Approved local trainer library only. No ComfyUI plugin registration required."""
    import io
    import wave

    import numpy as np
    from yue2_trainer.semantic import SemanticTokenizer, mert_features, predict

    root = Path(os.environ["FLAMORIS_YUE2_MERT"])
    head = Path(os.environ["FLAMORIS_YUE2_HEAD"])
    if (
        not root.is_absolute()
        or not root.is_dir()
        or root.resolve() != root
        or not head.is_absolute()
        or head.resolve() != head
        or head.suffix != ".safetensors"
    ):
        raise ValueError("Local semantic resources required")
    checked(head, os.environ["FLAMORIS_YUE2_HEAD_SHA256"], 512 * 1024**2)
    interrupt = mm.throw_exception_if_processing_interrupted
    with SemanticTokenizer(head, str(root), device="cpu") as encoder:
        for i, row in enumerate(rows):
            interrupt()
            raw = checked(folder / f"{i}.wav", row["audio_sha256"], 30 * 1024**2)
            with wave.open(io.BytesIO(raw), "rb") as f:
                if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (24000, 1, 2):
                    raise ValueError("Invalid semantic audio")
                mono = (
                    np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.float32)
                    / 32768
                )
            features = mert_features(encoder.mert, encoder.processor, mono, interrupt)
            codes = predict(encoder.head, features)
            if (
                codes.ndim != 1
                or codes.dtype.kind not in "iu"
                or len(codes) < 25
                or abs(len(codes) - len(mono) / 960) > 3
            ):
                raise ValueError("Semantic duration mismatch")
            row["codes"] = codes.tolist()


def fit(clip, rows, rank, steps, context, seed, mm, end, eod, progress, semantic=None):
    import random

    import torch
    import torch.nn.functional as F

    rng = random.Random(seed)
    device = clip.patcher.load_device
    model = clip.cond_stage_model.model
    head = model.lm_head
    vocab, hidden = head.weight.shape
    dtype = torch.bfloat16 if mm.should_use_bf16(device) else torch.float32
    samples = [
        clip.tokenize(
            r["style"],
            lyrics=r["lyrics"],
            abc=r["abc"],
            cot="full",
            max_tokens=context,
            cfg_scale=1.0,
        )
        for r in rows
    ]
    if steps < len(samples):
        raise ValueError("Use at least one step per song")
    abc_end = end
    if semantic:
        start, end, first, count = semantic
        if first + count > vocab or not 0 < end < first:
            raise ValueError("Invalid codec vocabulary")
    for sample, row in zip(samples, rows, strict=True):
        if any(t < 0 or t >= eod for t in sample["abc_ids"]):
            raise ValueError("Reserved token in score")
        if semantic:
            if not row["lyrics"].strip() or any(not 0 <= t < count for t in row["codes"]):
                raise ValueError("Lyrics and valid semantic tokens required")
            sample["prefix"] = sample["prefix"] + sample["abc_ids"] + [abc_end, start]
            sample["abc_ids"] = [first + t for t in row["codes"]]
        window(sample, context, 0, rng, end)
    with torch.inference_mode(False), torch.enable_grad():
        init = torch.Generator(device="cpu").manual_seed(seed)
        down = torch.nn.Parameter(
            (torch.randn(rank, hidden, generator=init) / hidden**0.5).to(device)
        )
        up = torch.nn.Parameter(torch.zeros(vocab, rank, device=device))
        optimizer = torch.optim.AdamW([down, up], lr=0.001)
        order = list(range(len(samples)))
        for step in range(steps):
            mm.throw_exception_if_processing_interrupted()
            epoch, index = divmod(step, len(order))
            if index == 0:
                rng.shuffle(order)
            sample = samples[order[index]]
            ids, offset, targets = window(sample, context, epoch, rng, end)
            # Bound vocabulary-sized logits, even for long songs.
            chosen = sorted(rng.sample(range(len(targets)), min(128, len(targets))))
            if targets[-1] == end and chosen[-1] != len(targets) - 1:
                chosen[-1] = len(targets) - 1
            with torch.no_grad():
                # Estimate only this prefill, without reserving the entire song again.
                clip.load_model(dict(sample, prefix=ids, abc_ids=[], max_tokens=0))
                x = torch.tensor([ids], device=device, dtype=torch.long)
                states = model(x, dtype=dtype)[0][0]
                h = states[[offset + i for i in chosen]]
                logits = head(h).float()
                del states
            target = torch.tensor([targets[i] for i in chosen], device=device)
            optimizer.zero_grad(set_to_none=True)
            scores = logits + F.linear(F.linear(h.float(), down), up)
            if semantic:
                scores[:, :end] = -torch.inf
                scores[:, end + 1 : first] = -torch.inf
                scores[:, first + count :] = -torch.inf
            else:
                scores[:, eod:end] = -torch.inf
                scores[:, end + 1 :] = -torch.inf
            loss = F.cross_entropy(scores, target)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite planner loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_([down, up], 1.0, error_if_nonfinite=True)
            optimizer.step()
            progress.update(1)
        return {
            "model.lm_head.lora_down.weight": down.detach().bfloat16().cpu().contiguous(),
            "model.lm_head.lora_up.weight": up.detach().bfloat16().cpu().contiguous(),
        }


def job_key(job, digest):
    if not re.fullmatch("[a-f0-9]{32}", job) or not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("Invalid planner receipt")


class TrainPlanner:
    singing = False
    RETURN_TYPES = ("LORA_MODEL",)
    FUNCTION = "train"
    CATEGORY = "training/music"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "job": ("STRING",),
                "digest": ("STRING",),
                "rank": ("INT", {"min": 1, "max": 16}),
                "steps": ("INT", {"min": 1, "max": 1000}),
                "context": ("INT", {"min": 512, "max": 8192}),
                "seed": ("INT", {"min": 0, "max": 2**32 - 1}),
            }
        }

    def train(self, clip, job, digest, rank, steps, context, seed):
        import comfy.model_management as mm
        from comfy.text_encoders.yue2 import ABC_END, EOD
        from comfy.utils import ProgressBar

        job_key(job, digest)
        folder = Path(os.environ["FLAMORIS_YUE2_TRAIN_STAGE"]) / job
        if not folder.is_absolute() or folder.is_symlink():
            raise ValueError("Invalid stage")
        rows = json.loads(checked(folder / "dataset.json", digest, 16 * 1024**2))["rows"]
        if not 1 <= len(rows) <= 100:
            raise ValueError("Invalid song count")
        semantic = None
        if self.singing:
            from comfy.text_encoders.yue2 import CODEC_OFFSET, CODEC_SIZE, MUSIC_END, MUSIC_START

            semantic_codes(folder, rows, mm)
            semantic = (MUSIC_START, MUSIC_END, CODEC_OFFSET, CODEC_SIZE)
        with mm.cuda_device_context(clip.patcher.load_device):
            return (
                fit(
                    clip,
                    rows,
                    rank,
                    steps,
                    context,
                    seed,
                    mm,
                    ABC_END,
                    EOD,
                    ProgressBar(steps),
                    semantic,
                ),
            )


class TrainSinging(TrainPlanner):
    singing = True


class ApplyPlanner:
    RETURN_TYPES = ("CLIP",)
    FUNCTION = "apply"
    CATEGORY = "training/music"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "job": ("STRING",),
                "digest": ("STRING",),
                "steps": ("INT", {"min": 1, "max": 1000}),
                "strength": ("FLOAT", {"min": 0.0, "max": 1.5}),
            }
        }

    def apply(self, clip, job, digest, steps, strength):
        import folder_paths
        import safetensors.torch

        job_key(job, digest)
        root = Path(folder_paths.get_output_directory()).resolve()
        path = root / "flamoris-lora" / job / f"adapter_{int(steps)}_steps_00001_.safetensors"
        if path.resolve() != path:
            raise ValueError("Unexpected weights path")
        weights = safetensors.torch.load(checked(path, digest, 32 * 1024**2))
        up = weights["model.lm_head.lora_up.weight"]
        down = weights["model.lm_head.lora_down.weight"]
        shape = clip.cond_stage_model.model.lm_head.weight.shape
        if (up.shape[0], down.shape[1]) != tuple(shape) or not 1 <= down.shape[0] == up.shape[
            1
        ] <= 16:
            raise ValueError("Wrong planner adapter")
        result = clip.clone()
        key = "model.lm_head.weight"
        if key not in result.add_patches({key: ("diff", (up @ down,))}, strength):
            raise ValueError("Missing YuE2 language head")
        return (result,)


NODE_CLASS_MAPPINGS.update(
    FlamorisTrainSinging=TrainSinging,
    FlamorisTrainPlanner=TrainPlanner,
    FlamorisApplyPlanner=ApplyPlanner,
)
