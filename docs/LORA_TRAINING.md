# LoRA sheet training over Generation MCP

This optional profile uses the existing external MCP tools and the same exclusive
Controller job slot as image generation. Enable only for trusted callers with
training rights. Each submission can spend GPU time and leave persistent weights.
Internal Studio submission of training recipes is rejected.

## Operator setup

Keep the existing managed ComfyUI input mount and model catalog. Merge the following
reviewed classes into FLAMORIS_DECLARED_COMFY_NODES (JSON array). Default policy
does not enable training. Review installed implementations before granting access.
Adding general image nodes can also enable their ordinary declared-graph uses.

```json
["CheckpointLoaderSimple","LoadImage","ImageCrop","ImageScale","VAEEncode",
 "CLIPTextEncode","LatentBatch","ConditioningCombine","TrainLoraNode","SaveLoRA",
 "LoraModelLoader","EmptyLatentImage","KSampler","VAEDecode","ImageBatch","SaveImage"]
```

Use a compatible checkpoint with CLIP and VAE and a BF16-capable runtime.
Allow space for weights in ComfyUI output. No automatic deletion, model
installation, activation or promotion is performed.

## Example with synthetic parameters

Upload 1–4 managed PNG, JPEG or WebP images (up to 8 MiB each) using
inputs.upload.begin/write/finish. Each crop has a one-based source number.
Omitting source selects 1. Use consecutive numbers with at least one crop per
image. Bind 1 to sheet, 2 to sheet2, 3 to sheet3 and 4 to sheet4. Each source
is decoded and checked against its own crop coordinates before submitting.
Previously registered single-sheet definitions still work without changes.
Call comfy.register with this example after substituting an installed checkpoint.
Definitions include captions and are shared. Do not put secrets in them.

```json
{
  "name": "LoRA training sample",
  "declaration": {"profile":"lora-sheet-v1"},
  "graph": {
    "checkpoint":"example.safetensors",
    "crops":[
      {"source":1,"x":0,"y":0,"side":256,"caption":"sample_id, portrait, neutral"},
      {"source":2,"x":16,"y":0,"side":256,"caption":"sample_id, portrait, smiling"}
    ],
    "preview":"sample_id, portrait, looking away",
    "seed":42, "rank":2, "steps":96
  }
}
```

Supply a total of 1–12 square crops in source pixels, each side 32–2048, inside the image.
Use plain captions and preview text up to 512 characters without slash, backslash,
colon or leading dollar. The example shows defaults for seed (unsigned 32-bit),
rank (1–4) and steps (1–256). Training uses 256 px, AdamW, learning rate 0.0001,
batch 1, checkpointing and offloading. Each run starts from the checkpoint.

Call workflows.build with template set to the returned id and parameters
`{"sheet":"<first managed input ID>","sheet2":"<second managed input ID>"}`. Check the graph, then call jobs.submit once with
workflow_id. Poll jobs.status with job_id. Use jobs.cancel only for that job.
An uncertain submission must be reconciled, never automatically resubmitted.

After completion jobs.result materializes two 512 px previews in order (base then
adapted, same seed) and returns lora.output relative to ComfyUI output,
bytes, sha256, steps, rank and pairs. The first save is expected under
`flamoris-lora/<job_id>/adapter_<steps>_steps_00001_.safetensors`.
Receipt verification streams at most 256 MiB, checks BF16 layout and paired ranks,
and does not load tensors or measure training quality. A missing or incompatible
weight file can fail result retrieval after execution. Inspect the existing output
and retry retrieval only. Preview assets remain accessible through assets.list/get.
