# Operator-granted Studio LoRA training

The authenticated internal HTTP adapter adds training.start and training.status.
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
  "Album":{"kind":"music","path":"/mnt/approved/music","yue2":true}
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
- YuE2 requires the native music configuration in YUE2_NATIVE_MUSIC.md including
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
