# Nano Banana 3

Optional paid image route on the shared Controller. Existing ComfyUI routes stay local.
Configure FLAMORIS_NANO_KEY_FILE with an operator-only secret file outside managed
content and FLAMORIS_NANO_MONTHLY_CALLS with a positive integer up to 10000.
Both are required. No endpoint overrides. Restart the shared host after changes.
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

Attempt counts persist per output root and UTC month, including rejected or
uncertain attempts. They are not invoice totals. Configure billing limits separately.
Cancellation after dispatch only observes status. Do not retry an unknown job.
Keep configuration and credentials available until active jobs are reconciled.
No automatic fallback. Output estimates exclude inputs, thinking and taxes.

[Google image API](https://ai.google.dev/gemini-api/docs/image-generation)
