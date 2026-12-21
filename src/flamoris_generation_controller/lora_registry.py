"""Explicit promotion of archived training receipts into the operator's LoRA root."""

import asyncio
import hashlib
import os
import re
import stat
from contextlib import contextmanager
from heapq import nsmallest
from uuid import uuid4

from .contracts import ControllerError, TrainedRegister
from .durable import Records
from .lora_training import is_training, training_summary, verify_header, weight_prefix
from .provenance import archived_provenance


@contextmanager
def directory(path):
    """Pin every component, including operator mounts. Never resolve a symlink."""
    fd = os.open("/" if path.is_absolute() else ".", os.O_DIRECTORY | os.O_RDONLY)
    try:
        for part in path.parts:
            if part == "/":
                continue
            if part == "..":
                raise ValueError("Invalid root")
            child = os.open(part, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def verify(fd, name, receipt, target=None):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(name, flags, dir_fd=fd), "rb") as source:
        info = os.fstat(source.fileno())
        size = receipt["bytes"]
        if not stat.S_ISREG(info.st_mode) or info.st_size != size:
            raise ValueError("Invalid weight file")
        prefix = source.read(8)
        length = int.from_bytes(prefix, "little")
        if not 2 < length <= min(8 * 1024**2, size - 9):
            raise ValueError("Invalid header")
        header = source.read(length)
        remaining = size - 8 - length
        if verify_header(header, remaining, receipt["rank"]) != receipt["pairs"]:
            raise ValueError("Invalid pairs")
        digest = hashlib.sha256(prefix + header)
        if target:
            target.write(prefix + header)
        while remaining:
            chunk = source.read(min(remaining, 256 * 1024))
            if not chunk:
                raise ValueError("Truncated weights")
            remaining -= len(chunk)
            digest.update(chunk)
            if target:
                target.write(chunk)
        if source.read(1) or digest.hexdigest() != receipt["sha256"]:
            raise ValueError("Digest mismatch")


def publish(fd, name, source, receipt):
    temp = ".pending-" + uuid4().hex
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    stream = os.open(temp, flags, 0o600, dir_fd=fd)
    try:
        with os.fdopen(stream, "wb") as target:
            with directory(source.parent) as parent:
                verify(parent, source.name, receipt, target)
            target.flush()
            os.fchmod(stream, 0o640)
            os.fsync(stream)
        verify(fd, temp, receipt)
        try:
            os.link(temp, name, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
        except FileExistsError:
            try:
                verify(fd, name, receipt)
            except (OSError, ValueError) as exc:
                raise ControllerError("lora_name_conflict") from exc
            return "already_registered"
        return "registered"
    finally:
        os.unlink(temp, dir_fd=fd)


class Registry:
    def __init__(self, controller, actor, operation):
        self.controller = controller
        self.settings = controller.settings
        grants = [
            g
            for g in self.settings.lora_grants
            if actor and (g.issuer, g.subject) == (actor.issuer, actor.subject)
        ]
        if len(grants) != 1 or (operation == "loras.register" and not grants[0].allow_register):
            raise ControllerError("lora_forbidden")
        self.actor = actor.model_dump()
        self.legacy = grants[0].legacy_jobs
        self.recovered = grants[0].recovered
        self.records = Records(self.settings.output_dir, "lora-registrations")

    def training(self, job_id):
        data = Records(self.settings.output_dir, job_id).read("metadata.json")
        if not data or data.get("job_id") != job_id or data.get("status") != "completed":
            return None
        owner = archived_provenance(data).get("external_provenance")
        if owner != self.actor and not (owner is None and job_id in self.legacy):
            return None
        if data.get("provider_id") != "comfyui" or data.get("schema_version") != 10:
            return None
        r = data.get("lora")
        if not isinstance(r, dict) and job_id not in self.recovered:
            return None
        graph = self.controller.workflows.definitions.get(data["definition_id"])[1]
        if not is_training(graph):
            return None
        params = graph["7"]["inputs"]
        expected = weight_prefix(job_id) + f"_{params['steps']}_steps_00001_.safetensors"
        if "lora" not in data:
            r = dict(
                output=expected,
                steps=params["steps"],
                rank=params["rank"],
                **self.recovered[job_id].model_dump(),
            )
        summary = training_summary(graph)
        # Older receipts may omit resolution. A recorded value must match the definition.
        if (
            r["output"] != expected
            or (
                "resolution" in r
                and (type(r["resolution"]) is not int or r["resolution"] != summary["resolution"])
            )
            or r["steps"] != params["steps"]
            or r["rank"] != params["rank"]
            or type(r["bytes"]) is not int
            or not 0 < r["bytes"] <= 256 * 1024**2
            or type(r["pairs"]) is not int
            or r["pairs"] <= 0
            or not re.fullmatch("[a-f0-9]{64}", r["sha256"])
        ):
            raise ValueError("Invalid training receipt")
        return {
            "job_id": job_id,
            "checkpoint": graph["1"]["inputs"]["ckpt_name"],
            **summary,
            **{k: r[k] for k in ("bytes", "sha256", "pairs")},
        }

    def page(self, after=None):
        with directory(self.settings.output_dir) as fd:
            with os.scandir(fd) as entries:
                ids = nsmallest(
                    17,
                    (
                        e.name
                        for e in entries
                        if e.name > (after or "") and re.fullmatch("[a-f0-9]{32}", e.name)
                    ),
                )
        rows = []
        for job_id in ids[:16]:
            try:
                row = self.training(job_id)
                if not row:
                    continue
                saved = self.records.read(job_id + ".json")
                name = None
                if saved and saved.get("sha256") == row["sha256"]:
                    saved = TrainedRegister.model_validate(saved)
                    if saved.job_id == job_id:
                        try:
                            with directory(self.settings.roots("lora")[0]) as fd:
                                verify(fd, saved.model_name, row)
                            name = saved.model_name
                        except (OSError, ValueError, IndexError):
                            pass
                rows.append({**row, "registered": bool(name), "model_name": name})
            except (OSError, ValueError, TypeError, KeyError):
                continue
        return {"loras": rows, "next_cursor": ids[15] if len(ids) > 16 else None}

    def register(self, job_id, model_name, sha256):
        row = self.training(job_id)
        if not row:
            raise ControllerError("lora_not_available")
        if sha256 != row["sha256"]:
            raise ControllerError("lora_verification_failed")
        roots = self.settings.roots("lora")
        if not roots or not self.settings.comfyui_output_root:
            raise ControllerError("lora_mount_required")
        source = self.settings.comfyui_output_root / (
            weight_prefix(job_id) + f"_{row['steps']}_steps_00001_.safetensors"
        )
        for other in roots[1:]:
            with directory(other) as fd:
                try:
                    os.stat(model_name, dir_fd=fd, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                raise ControllerError("lora_name_conflict")
        with directory(roots[0]) as fd:
            status = publish(fd, model_name, source, row)
            try:
                os.fsync(fd)
                verify(fd, model_name, row)
                self.records.write(
                    job_id + ".json", dict(job_id=job_id, model_name=model_name, sha256=sha256)
                )
                self.controller.catalog.require("lora", model_name)
            except (ValueError, OSError) as exc:
                raise ControllerError("lora_reconcile_required") from exc
        return {**row, "status": status, "model_name": model_name, "model_id": "lora:" + model_name}

    async def run(self, **args):
        register = "job_id" in args
        work = asyncio.create_task(
            asyncio.to_thread(self.register if register else self.page, **args)
        )
        try:
            result = await asyncio.shield(work)
        except asyncio.CancelledError:
            # Drain disk work before freeing the authority or accepting another writer.
            await asyncio.gather(work, return_exceptions=True)
            raise
        except PermissionError as exc:
            raise ControllerError("lora_permission_denied") from exc
        except (OSError, KeyError, ValueError, TypeError) as exc:
            raise ControllerError("lora_verification_failed") from exc
        if not register:
            return result
        try:
            specs = await self.controller.client.object_info({"1": {"class_type": "LoraLoader"}})
            spec = specs["LoraLoader"]["input"]["required"]["lora_name"]
            choices = spec[1]["options"] if spec[0] == "COMBO" else spec[0]
            ready = isinstance(choices, list) and result["model_name"] in choices
        except (KeyError, IndexError, TypeError, ValueError, OSError, TimeoutError):
            ready = False
        return {**result, "ready": ready, "error": None if ready else "lora_reflection_failed"}
