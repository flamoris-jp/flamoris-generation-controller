# Generated media and private job storage

Controller keeps `FLAMORIS_OUTPUT_DIR` as its private authority root. It contains
`job-authority`, `controller-authority`, job UUID archives, provider staging,
managed inputs and transfer/retention records. `FLAMORIS_WORKFLOW_DIR` remains the
retained recipe/definition directory. Neither root is a browsable media folder.

## Retired standalone music storage

Controller reads neither `FLAMORIS_YUE2_CONFIG` nor `FLAMORIS_YUE2_OUTPUT_ROOT`.
The ComfyUI music profile uses [its own configuration](YUE2_NATIVE_MUSIC.md)
and the standard private archive. It creates no standalone publication copy.

Before removing the previous provider, settle open requests and materialize
required outputs. If a legacy reservation survives, the Controller preserves
the journal, reports an unknown retired job and blocks additional submissions.
Reconcile with the previous compatible installation before proceeding. An
archive can serve only bytes already retained by Controller. Unfetched provider
outputs cannot be recovered by converting the recipe or retrying generation.

Remove obsolete provider settings and any dedicated publication mount through
the deployment manager. Keep private workflow and output mounts. Preserve
existing operator copies, including scores and private replay metadata.
This source change does not move, rewrite or delete user files.

## Finding and deleting data

| Data | Location / deletion |
| --- | --- |
| Existing standalone music bundles | Former operator-selected directory, managed separately |
| ComfyUI originals | ComfyUI's configured output root; provider retention rules |
| Controller job journals and lifetime lock | `FLAMORIS_OUTPUT_DIR/job-authority` and `controller-authority` |
| Private generated archives and staging | Job UUID directories under `FLAMORIS_OUTPUT_DIR`, including any retained provider staging data |
| Saved recipes and definitions | `FLAMORIS_WORKFLOW_DIR` |

`assets.delete` removes the requested Controller-managed archive copy only; it
does not delete provider originals or published operator bundles. Manual deletion
of a bundle likewise does not delete a Studio history entry or a private archive.
Drain/reconcile active or unknown work before maintenance; never remove authority
journals or the lifetime lock while a Controller is alive. Record exact host paths
and mount mappings in private operational documentation so later cleanup can find
all copies. Model weights, inputs, caches and native runtime installations are
unaffected by publication.


## External discovery receipts

`FLAMORIS_OUTPUT_DIR/job-authority/external-index.json` is a bounded private recent index (maximum 1,024 completed external jobs) used by the internal service discovery API. It records only job ID, monotonic sequence and verified non-secret issuer/subject. It is not a new job authority, user ACL or a media folder. Keep it with private job records; deleting it loses automatic historical discovery, while exact-job metadata/import and retained media remain separate. Existing reservations, job directories and operator-selected human output paths are unchanged.
