# Lambda Labs gotchas

Real failures observed across multiple ML projects on Lambda Labs. Check this list first when something on a Lambda H100 behaves unexpectedly.

## Image / OS

- **Use `lambda-stack-24-04`, not `lambda-stack-22-04`.** The 22-04 image ships an old PyTorch that's incompatible with NumPy 2.x; you'll hit cryptic `_ARRAY_API not found` errors as soon as you import torch.
- **Image IDs are region-scoped.** An image's `id` is unique per (family, region). Always look it up with `GET /images?family=…&region=…` for the region you're launching in. Launching with the wrong-region ID returns a confusing 4xx.
- **`gh200` is ARM64.** Many wheels (torchaudio in particular) don't ship arm64 builds. Stick to x86 SKUs (`h100_sxm5`, `h100_pcie`, `a100_*`) unless you've already verified your stack. `GET /instance-types` reports this as `instance_type.architecture` (`x86_64` / `arm64`) — `lc types` shows it in the `arch` column, so you never have to remember which SKUs are ARM. The built-in `--auto` preference omits gh200 for this reason.

## Network / firewall

- **Fortinet web filter blocks `raw.githubusercontent.com`.** Anything that downloads from raw.githubusercontent.com at runtime will hang, including `nltk.download(...)`. Fix: pre-download the data locally and `scp` it to `~/nltk_data/` on the box. Same applies to other CDNs intermittently — if a download hangs forever, suspect Fortinet first.
- **Outbound to most package registries works fine** (PyPI, conda, HuggingFace, GCS, S3). Only the GitHub raw-content CDN and a handful of others are filtered.

## Python deps

- **`numba` ↔ `coverage` conflict.** A fresh `pip install numba` after `coverage` is already installed can wedge with a metadata-version error. Fix: `pip install --upgrade coverage` first.
- **`torchaudio` must match system CUDA.** Lambda H100s use CUDA 12.8; install `torchaudio==<X>+cu128` (matching the torch you have). Mismatched builds segfault on first call into `torchaudio.transforms.*`.
- **`pip install -q` swallows useful errors.** Drop `-q` if a dep that should exist isn't importing.

## Process / state

- **Always check for a live process before launching.** Stale training processes survive SSH disconnects and silently steal the GPU; the next launch then OOMs at step 0 for no obvious reason. Use `ps auxf | grep -E 'train_|collect|probe_' | grep -v grep` — `ps auxf` shows nested processes through `uv run` / `bash -c` wrappers that a bare `pgrep -af python` misses. Cross-check `nvidia-smi`: **no-output pgrep + non-zero GPU utilisation = still running.**
- **Never use `pgrep -f` as a remote liveness monitor.** Over ssh, `pgrep -f <pattern>` matches the probing shell's own command line and reports "running" forever — a watch loop built on it never fires. Monitor on a log sentinel (a line the job prints) or on artifact mtimes instead. This cost ~11 idle metered hours on 2026-07-28.
- **Log silence is not death.** A Python process can go quiet for tens of seconds on a DataLoader worker fork, a model download, or a `torch.compile` JIT. Verify with `ps` + `nvidia-smi` before concluding a run crashed and relaunching over it.
- **Use the detached launch pattern** (see SKILL.md → Detached launch pattern) to avoid SSH holding the connection until the job finishes.
- **Lambda has no persistent boot disk.** Terminating an instance wipes everything *except* attached filesystems. Mount a `file_system_names` for state you want to keep, or rsync to GCS/S3 before `down`.
- **Filesystems attach only at launch.** There is no attach-to-running-instance endpoint — forgetting `--filesystem` means terminating and relaunching.

## Auth / credentials

- **GCS service-account JWTs expire.** `gsutil` calls start failing with `Anonymous caller does not have permission` (or signed-JWT-expired) when the service-account JSON ages out. Re-create with:

  ```bash
  gcloud iam service-accounts keys create key.json \
    --iam-account=<your-sa>@<project>.iam.gserviceaccount.com
  ```

  Then `scp` the new JSON to the box and `gcloud auth activate-service-account --key-file=key.json`.
- **Lambda API key auth supports HTTP Basic with empty password.** `curl -u $KEY:` works; so does `Authorization: Bearer $KEY`. The Python CLI in this skill uses Basic.

## Rate limits

- **General API: 1 req/sec.** Bursts get 429.
- **`/instance-operations/launch`: 1 req per 12 s, max 5/min.** The CLI's `up --auto` already sleeps 12 s between launch attempts.

## Quirks that look like bugs

- **`region.name` and `region` show up at multiple nesting levels** in the responses (sometimes `instance.region.name`, sometimes `instance.region` is itself a string). Always use `inst.get("region", {}).get("name")` defensively.
- **`status` values** include `booting`, `active`, `unhealthy`, `terminating`, `terminated`. SSH is only reliably reachable when `status == "active"` AND `ip` is set, *and* even then there's a few-second window before `sshd` is actually listening — poll with a `ConnectTimeout=5` SSH probe rather than trusting status alone.
- **Capacity comes and goes by the minute.** A type that has zero `regions_with_capacity_available` right now may have capacity 30 s later. `up --auto --wait` is almost always the right call.

## Image family resolves to a STALE build in some regions (fixed in lambda_cli 2026-08-15)

`/images` is not version-ordered and the order differs per region. On
2026-08-15, us-south-2 listed `lambda-stack-24-04` build `24.4.3-1722`
(**driver 570**, CUDA 12.8 userspace) before `24.4.4-2141` (**driver
580**), while us-east-1 listed newest-first. First-match resolution
therefore booted a stale image in us-south-2: torch 2.11's cu130
wheels could not initialize CUDA, fell back to CPU, and the repo guard
refused (cost one 2xH100 launch, ~$1). `_resolve_image_id` now
version-sorts and takes the NEWEST build of the family. Belt-and-braces
on any new box: `cat /proc/driver/nvidia/version` — driver < 580 with a
cu130 torch pin means give the box back (or pass an explicit newer
image id).

## Check status.lambda.ai BEFORE choosing a region (2026-08-15, cost ~$8 + 50 min)

A region can be actively broken while the API reports every instance
`active` and `types` happily sells you capacity there. On 2026-08-15,
us-south-2 delivered a box whose network died ~3 min after boot (SSH
timeout, 100% ICMP loss, Lambda's own lambdaspaces proxy returning 530,
restart API erroring `global/internal-error`) and then a second box that
wedged in `booting` for 18+ min — while the status page carried
"Instances Unreachable in us-south-2 region / investigating" (posted
18:28Z). Nothing in the instances API surfaces this.

Scriptable pre-launch check (statuspage.io JSON):

```bash
curl -s https://status.lambda.ai/api/v2/summary.json | \
  python3 -c "import json,sys; d=json.load(sys.stdin); \
print(d['status']['description']); \
[print('INCIDENT:', i['name'], '|', i['status']) for i in d['incidents']]"
```

Rule: before `up --region X`, grep the incidents for X. An open
"investigating" incident naming your region → pick another region (or
wait). If a box you already hold goes dark mid-session, check the status
page BEFORE burning time on restarts — a posted incident means cut over
immediately (terminate, relaunch elsewhere); the restart endpoint
usually errors on an unhealthy host anyway.
