# Operator-granted Studio LoRA training

The authenticated internal HTTP adapter adds training.start, training.status and training.score.
The external catalog stays unchanged. Generic internal jobs.submit still rejects
LoRA recipes. Use a private trusted Studio service identity. The service asserts
the authenticated owner UUID, never a browser-supplied account. Grant only
approved operators and datasets. No GPU work is enabled by default.

## Configuration

Mount each approved collection read-only on Studio and Controller. Keep the
same filenames and bytes. Set FLAMORIS_STUDIO_TRAINING on the Controller with
a UUID and collection label matching Studio. Synthetic example

~~~json
{"00000000-0000-0000-0000-000000000001":{
  "Portraits":{"kind":"image","path":"/mnt/approved/images","checkpoints":["sample.safetensors"]},
  "Album":{"kind":"music","path":"/mnt/approved/music","planner":true,"yue2":true}
}}
~~~

Grant start separately in Studio. No user-writable ancestors, symlinks, devices
or untrusted mounts. Never make the inbox, staged excerpts or ComfyUI history
public. ComfyUI receives private media or conditioning data and retains inputs,
history and outputs. Use an isolated, trusted installation. Plan retention and
disk limits. No automatic promotion, original deletion, or model downloads.

- Images require the installed nodes and approvals in LORA_TRAINING.md.
  Only fresh sheet training is supported here. The server compiles and checks
  the fixed graph, validates source dimensions and uploads bounded images.
- The acoustic profile requires the native music configuration in YUE2_NATIVE_MUSIC.md including
  the matching model digest and an encoder-equipped native checkpoint. Use
  the referenced ComfyUI source revision. Approve TrainLoraNode and SaveLoRA
  in addition to the native nodes. Install the entire repository directory
  comfy_nodes/flamoris_yue2_dataset under ComfyUI custom_nodes. This module is
  separate from the Python wheel. Restart ComfyUI as part of an authorized rollout.
  Do not add FlamorisYuE2Dataset to the general graph allowlist.
- Set FLAMORIS_YUE2_TRAIN_STAGE on both processes to a private shared local
  directory. The Controller needs write access and ComfyUI needs read and
  directory traversal access, including new subdirectories. Use a dedicated
  group and restrictive umask. Allow up to 384 MB of PCM per request. Admission
  stops at 64 staged directories. Review retained derivatives outside active
  runs before reaching capacity.

## Acoustic profile

Controller checks the approved checkpoint, media digests, text and duration,
then uses PyAV to decode one seed-selected stereo window per track at 48 kHz.
The custom node verifies staged hashes, encodes the real waveform through
the YuE2 VAE and constructs a text-only prefix KV cache using the pinned
YuE2 encoder. It passes one conditioning entry per example and matching
25 Hz latent frame boundaries to the built-in TrainLoraNode. No synthetic
semantic sequence is paired with a recording. This experimental text-only
context differs from inference with generated semantic tokens. It trains
the acoustic model only. Score generation, semantic prediction and VAE weights
are frozen. It does not learn lyric timing or provide a vocal identity model.

Limit text to 2048 prefix tokens per example and 4 GiB cumulative KV storage.
Use a small batch first. Short clips, absent encoder weights, incompatible node
contracts or insufficient memory can fail a run. Validate quality separately.

## Recovery and acceptance

Start receives owner, request_id and manifest. The ID is the SHA-256 of the
Studio canonical snapshot excluding id and created. Status takes owner and
request_id only. The shared JobStore journal blocks conflicting work across
restarts. Never downgrade with outstanding work. A lost acknowledgement retains
the reservation and is never resubmitted. Reconcile against the private queue,
history and job-specific weight folder before operator recovery. A completed
status requires validated BF16 adapter pairs and a digest. The returned path
is relative to ComfyUI output. The Studio route does not register adapters.

CI uses synthetic files and simulated provider responses. The optional CPU test
uses real tensors with stand-in text and audio encoders. Before production,
verify a short licensed clip with rank 1 and two steps, check GPU memory and
loss, load the resulting adapter independently, and compare matched-seed audio.
Repeat with one approved image. Live model compatibility and quality remain
unverified until those checks succeed.

## Composer profile

Grant planner separately from yue2 (acoustic). Install the updated custom node
directory and shared private stage above. Enable the pinned SheetSage2 CPU
provider and native YuE2 configuration, including SaveLoRA. Keep the planner
nodes off general graph allowlists. ComfyUI needs local read access to its own
output directory. Never expose the staged data, scores, history or weights.

1. sheetsage2-batch-v1 reserves the shared job slot for up to 100 files.
   Decode pinned WAV, FLAC or MP3 to 24 kHz mono. Process one file at a time,
   up to 600 seconds per source. Reject duration mismatch over one second.
   Only ready tracks can be selected. Review failures before proceeding.
   Monitor the existing provider timeout, disk budget and 128-run limit.
   The ordinary managed transcription recipe still limits requests to 120 s.
2. yue2-planner-v1 consumes reviewed ABC and optional lyrics and style from
   the same owner's completed batch and dataset. Only edited fields travel
   with the new receipt. The node freezes the backbone and fits low-rank
   factors on model.lm_head with shifted ABC targets, including the genuine
   end token. It samples up to 128 positions per step. Longer scores rotate
   between opening, closing and interior spans. Keep the full prompt short
   enough to leave 64 tokens in the selected context. Use multiple passes.
3. yue2-compose-v1 checks the parent receipt and checkpoint, verifies the
   adapter digest, patches a cloned CLIP and returns ABC only. Compare strengths
   zero and one at the same seed. Neither semantic singing nor timbre trains here.

This is experimental. CI simulates providers. Validate a licensed track on the
target runtime before production. Do not restart during CPU transcription.
A lost process association requires operator reconciliation, never blind retry.

## Optional experimental singing profile

Set both planner and singing to true on a music grant. The additional
training.audio operation stays private. Keep the acoustic grant independent.

Install the updated custom node package. In its Python environment expose only
the reviewed yue2_trainer library from
[soul0710/ComfyUI-YuE2-Trainer2](
https://github.com/soul0710/ComfyUI-YuE2-Trainer2/tree/6a9355efff60589d93b41b569676f09d5db85d09/yue2_trainer)
and its dependencies. No extra node registration is required. Configure

- FLAMORIS_YUE2_MERT as an absolute local m-a-p/MERT-v2-FullSong directory,
  including feature extractor, configuration, model code and safetensors.
  The library executes local custom model code. Audit and pin those files,
  keep resources operator-owned and read-only and run offline.
- FLAMORIS_YUE2_HEAD as an absolute path to tokenizer_head_joint_v9.safetensors
  from Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4.
- FLAMORIS_YUE2_HEAD_SHA256 as its verified lowercase SHA-256. Review licenses
  separately before use. The service does not provision these dependencies.

yue2-singing-v1 verifies selected originals again and stages private 24 kHz mono
WAVs (up to 28.8 MB per song). CPU MERT feature extraction and code prediction
run sequentially. Predicted whole-mix codes at 25 Hz are approximate. Supply
accurate performed lyrics, including repeats and readings. No isolated stems,
forced alignment, phoneme labels or voice cloning. The loss covers only semantic
codes and the genuine music terminator after a full text and ABC prefix.
Long music sequences use rotating windows. Shorten a score or increase context
if fewer than 64 positions remain. Exclude instrumental tracks.

For a 16 GiB pilot start with one short song, rank 2, 2048–4096 context and
two steps. The frozen 3B AR backbone is roughly 6 GiB at BF16. Rank 2 has
373504 trainable parameters. The 128-position FP32 logit tensor is about
90 MiB. Other buffers, device kernels, model residency and allocation overhead
are additional. Measure peak usage on the target accelerator before scaling.
Only a CPU stand-in and simulated provider paths have been tested.

Use yue2-audition-v1 to compare strengths 0 and 1 with identical ABC, style,
lyrics and seeds. This applies a verified adapter to semantic generation and
uses native synthesis for 8–30 seconds within the configured duration limit.
The owner may retrieve WAV while the matching history and output remain.
No semantic or audio data is written into the ABC MIDI export.
