# Archive plan — runs/ to GCS before R6 (2026-11-07)

**Status:** DONE 2026-11-07.
- **Approval:** the user approved the whole runs/ tree and confirmed the
  10-08 empty was a manual cleanup with no lifecycle rule.
- **Push:** 15:49:55Z → 16:10:16Z, `pushed
  gs://toy-wm-artifacts/toy-wm/datasets/toywm_runs_r0r5/v0/`, as the
  jepawm-storage service account.
- **Verify:** full re-download to a fresh directory, 16:10:29Z →
  16:11:28Z: **`verified 18492/18492 files`**.

## What

One immutable snapshot of the **whole `runs/` tree**, not only the
R5-recipe subset:

| field | value |
|---|---|
| dataset | `toywm_runs_r0r5`, version `v0` |
| files | 18,492 |
| bytes | 3,174,412,147 (3.17 GB) |
| checkpoints | 240 `.pt` (r1 9 · r2 21 · r3 84 · r4 45 · r45 81) |
| corpora | every R1–R4.5 corpus (`r1_corpus_v1` … `r45_corpus_t2rec`), `r4_tapelib`, `r4_peek` |
| also | heldout eval dirs (per-scene `index.json` + episode npz), sheets, vids, chain logs, truth JSONs |
| manifest | SHA-256 + bytes per file, `git_head a5569d1`, host, UTC time |
| manifest sha256 | `6254c63ba377b5271e0c3e13ac7048386955b6451581ae8d58143b2a3b382bd3` |

**Why the whole tree:**
- At GCS Standard rates this costs about $0.06/month.
- Every "subset" rule is a provenance trap. The anchor needs the
  per-scene `heldout*/index.json` originals, which the committed reads
  do not carry, and the 20k/40k ckpts are the only way to run a
  peak-then-collapse check later.
- r1/r2 ckpts are world-v1 (pymunk) and are not re-evaluable at current
  code. Archive them as the historical record anyway.

## Where

`gs://toy-wm-artifacts/toy-wm/datasets/toywm_runs_r0r5/v0/<runs-relative paths>`
plus `…/v0/MANIFEST.json`.
- The bucket is shared with the parent (its `.env` points at the same
  bucket), so everything goes under the `toy-wm/` prefix (RUNBOOK
  "Artifacts").
- Versions are immutable: `push` picks `max(v)+1` and refuses a
  non-empty target.

## How

`scripts/archive_runs.py`, cribbed from the parent's
`gcs_dataset_cache.py`. It uses the `gcloud storage` CLI and adds no new
dependency; it has 10 tests, including MIXED-defect fixtures.

```bash
uv run python scripts/archive_runs.py push \
  --manifest <scratch>/MANIFEST_toywm_runs_r0r5.json \
  --bucket toy-wm-artifacts --prefix toy-wm/datasets
uv run python scripts/archive_runs.py verify \
  --bucket toy-wm-artifacts --prefix toy-wm/datasets \
  --name toywm_runs_r0r5 --version v0 --dest <fresh dir on this VM>
```

1. `push` re-hashes every manifest file before uploading and aborts on
   any missing or mismatched file. Files created after the manifest
   (e.g. `runs/r6_anchor/`) are ignored and not uploaded.
2. It uploads with `cp --no-clobber` in about 381 per-directory batches.
   MANIFEST.json goes up **last**, so a version without a manifest is by
   definition incomplete.
3. `verify` downloads the entire version to a fresh directory: 3.2 GB,
   against 79 GB free on this VM. It re-hashes every file and must print
   `verified 18492/18492 files`. Per LEARNINGS B9, that line is trusted,
   not exit codes.
4. Record the result in RESULTS.md (R6 section, "archive"): the manifest
   sha, the verified line, and the gs:// path. The full manifest is
   2.2 MB, so it lives in GCS and in the local copy, not in git.
5. **Standing rule from now on:** every round close pushes that round's
   new runs/ dirs as a new dataset (for example `toywm_r6_phase1:v0`),
   then verifies before teardown. I'll add this to RUNBOOK "Artifacts"
   when the push lands.

**Identity:** the active gcloud account on this VM is the service
account `jepawm-storage@toy-wm`, the parent's GCS key.
- It can list objects in the bucket.
- Its write permission is untested, because testing it means writing.
- It cannot read bucket metadata (`storage.buckets.get` denied).
- If the push is denied, it should be re-run with
  `--account=alex.linde@aescape.com` (SPEC §7 addendum).

## Risks and asks

1. **Why was the bucket emptied on 2026-10-08?** If a **lifecycle
   delete rule** caused it, the archive would be deleted silently on the
   same schedule. The service account cannot read the bucket config.
   Please check with the owner account:
   ```
   gcloud storage buckets describe gs://toy-wm-artifacts \
     --format="yaml(lifecycle,softDeletePolicy,retentionPolicy,versioning,location)" \
     --account=alex.linde@aescape.com
   ```
   Recommendations:
   - no lifecycle delete rule on the `toy-wm/` prefix;
   - soft delete at 7 days or more (the GCS default);
   - optionally, object versioning.
2. **Single region.** GCS us-east1 is a durable copy. A second copy
   (e.g. a dual-region bucket or the Mac) is optional. Not proposed.
3. **Partial failure.** A re-run creates `v1`. A `v0` without
   MANIFEST.json is incomplete by the rule above; it would be deleted
   only with explicit user approval.
