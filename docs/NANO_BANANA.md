# Nano Banana 3

Optional paid image route on the shared Controller. Existing ComfyUI routes stay local.
Choose exactly one credential source. Set FLAMORIS_NANO_KEY_FILE to an operator-only
secret file outside managed content, or set FLAMORIS_NANO_API_KEY in a protected
service environment. Docker administrators can inspect container variables.
Set FLAMORIS_NANO_MONTHLY_CALLS and FLAMORIS_OMNI_MONTHLY_CALLS independently.
Use `unlimited` for no local monthly cap, 0 (default) to disable a route, or
1–10000 for a monthly attempt limit. Recreate the service after environment changes. No endpoint overrides.
Only enable on a trusted service whose generation callers are authorized to spend
and transfer prompts and references to Google. Health reports configuration,
not key validity. A non-generating GET of /v1beta/models/gemini-nano-banana-3
on generativelanguage.googleapis.com with the x-goog-api-key header can verify
access to model metadata. Never log headers. Generation is a separate paid test.

Use workflows.build with the following example, inspect the recipe, then submit
its workflow_id once using jobs.submit. Poll jobs.status and fetch assets normally.

```json
{"template":"nano-banana-3","parameters":{"prompt":"A blue ceramic cup","aspect_ratio":"16:9","image_size":"1K","transparent":false,"references":[],"accept_google_charge":true}}
```

References are up to four previously authorized managed image IDs, each at most
8 MiB. PNG, JPEG and WebP are normalized to PNG (12 MiB aggregate after conversion).
The Interactions request disables storage. Google service terms still apply.
The result is one managed PNG. No separate external storage export is performed.

For capped routes, attempt counts persist per output root and UTC month, including rejected or
uncertain attempts. They are not invoice totals. Configure billing limits separately.
Cancellation after dispatch only observes status. Do not retry an unknown job.
Keep configuration and credentials available until active jobs are reconciled.
No automatic fallback. Output estimates exclude inputs, thinking and taxes.

[Google image API](https://ai.google.dev/gemini-api/docs/image-generation)

## Video with Gemini Omni Flash

Set FLAMORIS_OMNI_MONTHLY_CALLS separately. Zero (default) disables video even
when paid images are enabled. Reuses the image provider credential. Usage counts are
separate. Both providers use the same Controller reservation and managed inputs.
Use workflows.build and jobs.submit once, then poll as for images.

```json
{"template":"gemini-omni-1.2-flash","parameters":{"prompt":"A single tracking shot over a meadow","mode":"text","duration":3,"resolution":"1080p","aspect_ratio":"16:9","references":[],"accept_google_charge":true}}
```

Video schema 17 supports text (zero images), start (one), frames (first and last)
and references (one to four ordered images). Frame intent is expressed in
the prompt. Duration is 3–15 whole seconds, capped at 10 for frames. Choose
16:9 or 9:16 at 360p, 720p or upscaled 1080p (default). The service requests URI delivery. Google hosts the clip and stores the video interaction (store=true) for URI delivery. Image requests retain store=false. The service checks readiness and downloads
the MP4 through the Google Files API. Only validated H.264 with optional AAC up
to 64 MiB is accepted. An inline response is also accepted. No video editing or
extension is requested. The 10-second postprocessing input bound remains unchanged. A timeout or invalid
response stays unknown. Never auto-resubmit. See the
[Google Omni guide](https://ai.google.dev/gemini-api/docs/omni).

## Video recovery

Submit Gemini Omni as a stored background interaction. Checkpoint the opaque ID privately and resume retrieval on status after interruption or restart. No paid replay. Distinguish submit, generation, response, download, validation and save failures. Explicit cancellation can close a restored legacy local wait without claiming Google cancellation. Live and unacknowledged new submissions remain protected.

Poll the original job. After a generation or download interruption, wait 30 seconds before checking again. If the initial connection fails before receipt of the Google ID, reconcile independently. Never assume an unknown request is free. For a restored pre-receipt wait, confirm completion externally before explicitly closing the local wait. This does not remove provider files or reverse charges.

## Monitoring and reconciliation

The shared controller checks active Nano Banana and Omni work every five seconds after invocation and before admission. An acknowledged successful job keeps its media and becomes completed. If Google confirms video completion but local validation fails or bounded download recovery runs out, the local delivery fails and releases the slot. Unknown acceptance stays reserved.

Use jobs.status with job_id "recent", "recent:active", "recent:unknown:gemini-omni" or "recent:completed:gemini". Results include up to 20 jobs of the verified caller in this process plus eligible recent completed archives (up to 32 archive candidates). No prompts, media, credentials or upstream identifiers are included.

An unacknowledged Omni submission cannot be polled at Google without a confirmed interaction ID. Check the exact request independently. Only after verifying a terminal outcome, the same signed caller can use jobs.cancel with job_id "confirmed-completed:<job_id>", "confirmed-failed:<job_id>" or "confirmed-cancelled:<job_id>". This records the attestation, ends only a stopped local wait and never claims a Google cancellation, downloads a result or authorizes resubmission. Plain cancellation cannot attest an outcome. Never infer completion from elapsed time.
