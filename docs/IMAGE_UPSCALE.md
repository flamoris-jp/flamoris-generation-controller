# Bounded Real-ESRGAN single-image enlargement (Controller #37)

Controller 1.4.0 adds `upscale_model` → `upscale_models` to the ordinary model
catalog. Existing `.pth` metadata discovery, relative names, duplicate-root and
symlink confinement remain in force; discovery never deserializes weights.

The two initial examples select `RealESRGAN_x4plus.pth` (RRDBNet x4) and
`realesr-animevideov3.pth` (SRVGGNetCompact x4). The latter is still a single-image
operation here. Model names do not select a video capability.

## Admission

Use declaration version 1, existing image recipe schema 10 and graph-free
metadata schema 3. Studio's exact descriptor shape is unchanged. No new tool,
provider, scheduler, graph-composition or automatic qualification service exists.
Model selection uses the existing catalog; the loader must have `role=model`,
`model_kind=upscale_model` and explicit choices. A constant or ordinary parameter
cannot bypass model validation. Prefer one independent definition per model.

Any declaration containing UpscaleModelLoader or ImageUpscaleWithModel must have
exactly this topology, regardless of node IDs or parameter names:

```mermaid
flowchart TD
  A[LoadImage] --> C[ImageUpscaleWithModel]
  B[UpscaleModelLoader] --> C
  C --> D[ImageScale]
  D --> E[SaveImage]
```

The source image is one required managed-input binding. Width/height are bounded
integer parameters; method=`lanczos` and crop=`disabled` are constants. The single
SaveImage prefix is Controller-owned. Existing installed-spec/type/slot/cycle/
reachability/literal validation and operator node policy run as before.

Operators review node code, then **add** these exact classes to the existing
`FLAMORIS_DECLARED_COMFY_NODES` set, retaining other allowed classes:

```json
["LoadImage","UpscaleModelLoader","ImageUpscaleWithModel","ImageScale","SaveImage"]
```

Object information is an interface description, not proof of safe code. Never
bypass a refusal by another ingress, node alias, direct POST or model kind.

## Reviewed weights

`FLAMORIS_IMAGE_UPSCALE_MODELS` is an operator JSON mapping, default `{}`:

```text
upscale_model:relative_filename → {native_scale: 4, sha256: reviewed SHA-256}
```

It attaches execution conditions to ordinary catalog IDs; it is not another model
discovery source. Registration checks every retained enum choice. Build/prompt
and submit preflight check the selected weights again. Local bounded CPU hashing
(at most 1 GiB, 30 seconds, no deserialization) rejects unapproved, changed,
missing, ambiguous or oversized files. Only scale 4 is accepted in this slice.

Use the same read-only approved model store in Controller and ComfyUI. Matching
filenames in `/object_info` do not prove matching remote bytes. Check ComfyUI's
model search roots/order for same-name shadows. Review upstream provenance and
licenses separately. Do not change weights while accepted work is active.

## Bounds and results

| Boundary | Contract |
| --- | --- |
| Input | One PNG/JPEG/WebP, 8 MiB, single frame, opaque 8-bit RGB, EXIF orientation 1 |
| Input dimensions | Each edge 64–1024, at most 1,048,576 pixels |
| Native intermediate | Four times each input edge; at most 4096 per edge / 16,777,216 pixels |
| Target | Integer edges 64–4096; greater than the input and no greater than native x4 |
| Aspect | Exact integer cross-product equality; no stretching, implicit crop or zero/automatic dimension |
| Result | Exactly one owned, completely decoded RGB PNG, requested dimensions, at most 64 MiB |

RGBA/CMYK/16-bit/animated/rotated inputs are explicitly unsupported in this first
slice. Color-profile retention is not promised. For example 640×360→1920×1080
first creates a 2560×1440 native intermediate; 960×540 creates 3840×2160.
These are initial admission limits, not measured GPU capacity or quality claims.

Build validates recipe values, stored node specs and catalog/approval. It does not
acquire image leases or inspect image bytes. Submit rechecks current object_info,
policy, weights and input SHA, then validates input-dependent size/aspect before
provider staging/POST. Existing reservation-before-submit, copy leases,
scoped cancel and unknown/no-replay remain unchanged.

Small private `image-upscale-receipts-v1` records capture job/definition, managed
input SHA, model SHA/scale and expected output. They never authorize replay or
release reservations and do not reuse the retired `verification` journal key.
Accepted work can be recovered without loading/requiring the weights again.
Missing/corrupt receipts retain the reservation and deny publication pending
reconciliation; they do not destroy journals or production inputs.

On provider completion, verify owned prefix, count and actual PNG bytes before
publishing success. Persist verified bytes as the existing job's `000.png` and
record its SHA before returning completed. Thus archive retrieval survives a
restart before the first result request. Invalid content yields failed with
`upscale_output_invalid`, provider_status=completed and no published outputs;
transient download failure remains retrievable, without resubmitting inference.
Streaming never exposes an unverified first chunk. Existing AssetFiles and
transfer hashing remain the storage/transfer authority.

## Matched rollout

1. Build/test and pin the Controller revision in Generation MCP's source and
   frozen production dependency list. Update the facade image/component versions.
2. Check current Generation active/unknown work and retained input-copy debt;
   preserve operator configuration, tokens, mounts and production data.
3. Deploy one new co-hosted authority through the existing Updater. Its ordinary
   update deliberately retains environment bytes and runtime bindings. It does
   not enable this profile or grant node/model permission by itself.
4. Through an authorized host administration path, merge the reviewed node set
   and weight approvals into the existing environment; configure the existing
   shared ComfyUI input mount. Do not use a Files/Blender sandbox to administer
   unrelated host services or silently rewrite Updater's recorded bindings.
5. Recheck health, `models.list`, actual installed specs, then register each
   example through `comfy.register/get`. Record IDs and digests returned by that
   authority. Refresh the checked Hub schema catalog for the new model kind.
6. Test tiny managed RGB input, then 1080p separately for each model. Verify
   output SHA/dimensions/count and Studio ownership/settings reuse. Do not
   automatically delete originals, tests or retained previous executables.

Older versions cannot admit the new kind. Do not downgrade over active or unknown
new work. Preserve new definitions/receipts and reconcile with the matched owner.

## Evidence and future work

Synthetic CI fixtures exercise both filenames, approval/policy failures,
bindings, resources, provider outputs, reservation contention and restart without
replay. They do not establish installed loader/Spandrel support. Registration
remains validated/installed_object_info with live_provider_verified=false and
generation_verified=false; no `require_ready=true` qualification is introduced.

Record source CI, operational configuration, registration, real GPU completion
and visual review separately. Compare identical input/target with Lanczos,
x4plus and animevideov3. Technical success and preservation of feathers, snow,
mist, gradients and realistic texture are independent decisions. Definition
digest does not hash weights; keep per-job input/model/output SHA evidence.

SeedVR2 needs its own DiT/VAE types and bounded contract. Video needs managed
clips/frame order/count, total pixel/storage budgets, FPS/duration/audio and
temporal checks. RIFE and LTX retain their own constraints. Do not loosen Wan/H3
bounds or automatically compose or fan out single-image jobs to imply video
support.
