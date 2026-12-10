# Resident Irodori speech API

The optional HTTP transport reuses the shared Speech recipe, JobStore and Asset
authority. It calls the existing resident Irodori server; it does not start a
runtime, load a second model, download weights or switch the GPU.

The adapter is reviewed against [Irodori-TTS-Server
61012c760f22f7b4a6c21c5c5f8f9e148120b6f9](https://github.com/Aratako/Irodori-TTS-Server/tree/61012c760f22f7b4a6c21c5c5f8f9e148120b6f9).
The profile names the reviewed API contract revision, not an attestation of the
running server source or model weights.

## Configuration

Set `FLAMORIS_IRODORI_URL` to the operator-configured HTTP origin, for example
`http://127.0.0.1:8088`. It must contain no user information, query, fragment or
path beyond `/`. Loopback refers to the Controller host/network namespace. Use
the existing trusted private network; neither service needs public exposure.
Configure `FLAMORIS_IRODORI_MODEL` when the server uses a different model ID
(default `irodori-tts`). Optional `FLAMORIS_IRODORI_TOKEN` supplies server
authentication; keep it private. `FLAMORIS_IRODORI_TIMEOUT` bounds the entire
recording request to 5–1800 seconds (default 900). This budget includes reference
preparation, synthesis, waveform decoding, watermarking and response transfer.
An explicit existing value of 300 remains 300; update the operator configuration
when adopting the longer budget. Synthesis and post-processing may exceed the
requested audio duration; the request timeout remains a separate finite bound.

`FLAMORIS_IRODORI_CONFIG` remains the original CLI transport. Configure exactly
one transport. No configuration leaves Speech disabled. The HTTP adapter checks
`GET /health` with a five-second timeout and bounded JSON; `status=ok`, exact
model ID and boolean `runtime.loaded=true` are required. A stopped server makes
Speech unavailable while Controller and Image remain usable.

The schema-4 `speech-no-reference` descriptor/build identify
`irodori-server-no-reference-v1`, `server_contract_revision`,
`reference_audio=false` and `candidates=1`. Qualification is
`configured-http-contract`; readiness stays `not-attested`. Deploy the matched
Studio contract and enable `STUDIO_SPEECH_ENABLED=true`. Existing CLI discovery
continues to identify `irodori-no-reference-v1` and configured local resources.

## Recording and result

One task sends one `POST /v1/audio/speech`: text, optional caption, duration,
steps and seed use the existing bounds. The adapter explicitly disables reference
audio and text chunking, chooses one sequential candidate and requests WAV.
Credentials, model URLs, reference paths and arbitrary upstream options never
enter browser parameters. The returned WAV must satisfy the existing mono,
sample-rate, finite-sample, 31-second and 8-MiB bounds before it becomes an
`audio` output. Directory-fd confinement and digest checking protect publication
and later materialization. Normal owned Studio playback/download apply.

Redirects and environment proxies are disabled. Provider errors omit raw
response bodies. A timeout, lost/partial/oversized response or unconfirmed server
error stays `unknown` with the shared reservation held. No retry or fallback is
performed. Complete invalid output fails without publication. Staging retains
the existing 128-execution bound; completed asset retention and staging cleanup
are separate operator tasks.

The reviewed API has no targeted cancel or durable request-status endpoint.
Cancellation stays `cancel_requested` while the original response is observed;
the eventual recording may complete. Disconnecting HTTP cannot certify that GPU
inference stopped. Closing/restarting Controller preserves uncertain admission;
a staged WAV or healthy server never proves completion after restart. Reconcile
unknown work using the actual runtime before allowing another recording.

## Offline reconciliation of a settled request

If the response was lost, first match the provider execution ID to actual runtime
logs and confirm that synthesis has finished or was definitively stopped. A
healthy service or elapsed timeout alone is insufficient. A completion log proves
execution settlement, not intelligible speech or receipt of the audio.

Stop the Controller host before using the local-only operator command:

```sh
flamoris-reconcile-irodori --output-root /configured/output/root \
  --job-id EXACT_JOB_ID --execution-id EXACT_PROVIDER_EXECUTION_ID \
  --evidence-note 'Operator matched runtime execution and confirmed settlement'
```

The default is a dry run. After reviewing the exact target and runtime evidence,
repeat with `--confirmed-runtime-settled --apply`. The command acquires the same
output-root lifetime lock, rejects another live owner, validates the exact active
Irodori speech identity and resident HTTP staging, then durably preserves the
original reservation and operator evidence in
`job-authority/reconciled-<job-id>.json` before releasing that reservation.
It refuses other jobs/providers and retired recipes. An uncertain write stops
without claiming success; an explicit retry validates the retained receipt.

Restart the host and verify admission before submitting a new recording. No
request is replayed, no output is adopted or marked successful, and neither the
remote reference voice nor existing input/output files are deleted. The old
unknown request is retained as an operator reconciliation receipt; this does not
publish a playable asset or repair a Studio history entry. Normal MCP/HTTP tools
still cannot release unknown work automatically. The command can also be run as
`python -m flamoris_generation_controller.speech_recovery`.

## Acceptance and rollback

Fake HTTP/WAV tests cover payload mapping, loaded/model checks, strict contracts,
result validation, cancellation, response loss, shared reservation and restart.
Source/CI is separate from live acceptance. After the matched packages and private
configuration are installed, activate Irodori through the existing runtime
manager, record a short Japanese phrase in Studio, listen to it and verify owned
preview/download and another account's denial. Record actual output metadata and
receipt separately. Disable Studio Speech and remove the HTTP opt-in for rollback;
preserve all request fences, unknown journals and generated assets.

## Automatic recording duration (1.0.7)

New speech recipes default `seconds` to `null`. Omit it or pass null to let
Irodori estimate duration; the HTTP adapter omits its manual seconds option.
Explicit 0.5–30 second values remain fixed, and retained recipes with numeric
values keep that behavior. The existing 0.5–30 second HTTP estimation bounds,
WAV/byte limits and 900-second operation timeout remain independent safeguards.
The CLI adapter also omits --seconds for automatic mode; prediction depends on
the configured checkpoint (older checkpoints may use their upstream fallback).
Automatic duration is not a guarantee of pronunciation or output quality.

Descriptors retain a numeric control with nullable=true and a null default.
Studio must use the matched automatic-duration contract before this Controller
is deployed; older strict Studio speech descriptors do not match the new form.
No new external MCP tool, job authority, provider retry or model activation is added.

## Optional speaker guidance (1.4.1)

Both schema-4 and schema-9 recipes accept optional `cfg_scale_speaker` (0–10)
and `speaker_kv_scale` (greater than 0, at most 10). Only finite JSON numbers are
accepted; booleans and numeric strings are rejected. These are application
bounds. Null or omitted values are excluded from serialized recipes/build echoes
and from provider options, preserving defaults and the original scalar shape.
Explicit zero Speaker CFG remains zero. HTTP places values in the `irodori`
object under those exact keys; the pinned CLI uses `--cfg-scale-speaker` and
`--speaker-kv-scale`. Saved recipes retain explicit values across reload.

The descriptor adds the two nullable optional numeric controls without changing
recipe/profile IDs or the reviewed server revision: that revision already accepts
both keys. Deploy matched Studio 1.3.3 for extended discovery; old Studio's exact
catalog check will reject the extended descriptor. New Studio supports original
descriptors with blank overrides. No new MCP tools or job authority are added.
The reviewed runtime ignores speaker controls without reference audio; source
contract tests do not attest audible changes or reference similarity.
