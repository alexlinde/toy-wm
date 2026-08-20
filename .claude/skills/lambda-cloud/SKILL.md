---
name: lambda-cloud
description: Manage Lambda Labs GPU instances via the Lambda Cloud REST API — list capacity, launch H100/A100 boxes, SSH in, deploy training code, terminate. Use when the user mentions Lambda Labs, Lambda Cloud, lambda.ai, $LAMBDA_API_KEY, lambda-stack images, on-demand GPU rental, or asks to spin up / tear down a remote training instance.
---

# Lambda Cloud

Operate Lambda Labs GPUs via the [Lambda Cloud API](https://cloud.lambda.ai/api/v1) (OpenAPI spec bundled at `openapi.json`).

A self-contained Python CLI lives at `scripts/lambda_cli.py` — stdlib only, no extra deps. Use it for everything that maps to a single API call. For multi-step project workflows (uploading code, transferring data, launching training), wrap it in a project-local script — in this repo that wrapper is **`scripts/cloud.py`** (see [Wrapping for a project](#wrapping-for-a-project)).

This skill lives **inside the repo** at `.claude/skills/lambda-cloud/` (moved here 2026-08-09 from `~/.claude/skills/`), so it travels with a clone — including onto the `jepawm-dev` GCP session VM.

*Last verified against the live API: 2026-08-09 — bundled spec matches the served spec at `https://cloud.lambda.ai/api/v1/openapi.json` (both 1.10.0, identical path/operation sets); `status`, `regions`, `types` all exercised live.*

## Setup

The CLI reads `LAMBDA_API_KEY` from the env (or `--api-key`). Get keys at [cloud.lambda.ai/api-keys](https://cloud.lambda.ai/api-keys). Optional defaults to set per-project:

```bash
export LAMBDA_API_KEY=...           # required
export LAMBDA_SSH_KEY_NAME=...      # name registered in Lambda dashboard
export LAMBDA_INSTANCE_NAME=...     # how launched VMs are tagged
export LAMBDA_IMAGE_FAMILY=...      # default lambda-stack-24-04 (see Gotchas)
export LAMBDA_GPU_PREFERENCE=...    # comma-separated, ordered, e.g. "gpu_1x_h100_sxm5,gpu_1x_a100_sxm4"
```

In this repo all five live in `.env` (gitignored) and `scripts/cloud.py` loads them for you. Note `LAMBDA_SSH_KEY_NAME=space-audio` — the Lambda-registered key name is shared across projects; it is not a typo.

## Most-used commands

```bash
SKILL=.claude/skills/lambda-cloud          # repo-relative
alias lc="python3 $SKILL/scripts/lambda_cli.py"

lc status                                       # list running instances
lc types --gpu h100 --available-only            # what H100 types have capacity right now
lc up --auto --wait --wait-ready                # take the first available preferred GPU
lc up --type gpu_1x_h100_sxm5 --region us-south-2
lc ssh                                          # ssh into the only running instance
lc ssh --name my-run -- "tail -f ~/train.log"   # remote one-shot
lc down --all
```

`up --auto` walks `$LAMBDA_GPU_PREFERENCE` (or a built-in H100→A100 preference) and grabs the first type with regional capacity. Add `--wait` to poll capacity, and `--wait-ready` to block until SSH is open.

**Before pinning a region, check [status.lambda.ai](https://status.lambda.ai/)** (`curl -s https://status.lambda.ai/api/v2/summary.json`) for an open incident naming it — the instances API sells capacity in, and reports `active` through, region-wide outages (see gotchas.md, 2026-08-15).

**The built-in `--auto` preference is 1×-GPU-first on purpose.** Multi-GPU SKUs are *not* in it — an accidental `gpu_8x_h100_sxm5` is $31.92/h. When a round warrants a bigger box (SPEC §5 allows 2×/4×/8×), name it explicitly: either `lc up --type gpu_8x_a100_80gb_sxm4 --region us-east-1` or set `LAMBDA_GPU_PREFERENCE` for that shell only.

For anything not covered, use the escape hatch:

```bash
lc raw GET /instances/<id>
lc raw POST /instance-operations/restart --body '{"instance_ids":["<id>"]}'
```

## API surface (1.10.0)

34 operations across 24 paths, in 8 areas:

| Area | What you do here |
|------|---|
| **Instances** | `GET /instances`, `GET /instance-types`, `POST /instance-operations/{launch,restart,terminate}` |
| **Images** | `GET /images` — must be resolved per region (image IDs are region-scoped) |
| **SSH keys** | `GET/POST/DELETE /ssh-keys` — instance launches require exactly one key by name |
| **Filesystems** | `GET /file-systems`, `POST /filesystems`, `DELETE /filesystems/{id}` — persistent NFS, region-scoped |
| **Firewall** | `GET/PUT /firewall-rules` (legacy global), plus `firewall-rulesets/*` (newer per-instance) |
| **Regions** | `GET /regions` |
| **Audit / tickets / webhooks** | `GET /audit-events`, `tickets/*` (CRUD + attachments) |

Full per-endpoint detail: see [reference.md](reference.md). Raw spec: `openapi.json`.

## Workflow recipes

### Launch an H100 the moment one frees up

```bash
LAMBDA_GPU_PREFERENCE="gpu_1x_h100_sxm5,gpu_8x_h100_sxm5,gpu_1x_a100_sxm4" \
LAMBDA_SSH_KEY_NAME=my-key \
lc up --auto --wait --wait-ready
```

The CLI sleeps 60s between capacity checks and 12s between launch attempts (Lambda's launch endpoint is rate-limited to 1 req per 12 s).

### Bootstrap a fresh box for an ML project

After `--wait-ready` succeeds:

1. `rsync -av src/ ubuntu@$IP:~/proj/src/` (project's own code uploader)
2. `ssh ubuntu@$IP 'cd ~/proj && pip install -q -r requirements.txt'`
3. Launch training with `< /dev/null > log 2>&1 &` and `ssh -n` so SSH disconnects immediately. See [Detached launch pattern](#detached-launch-pattern) below.

In this repo, don't hand-roll those steps — `scripts/cloud.py sync` then `scripts/cloud.py setup` do them (`uv sync`, not `pip`), and `RUNBOOK.md` gives the current bootstrap sequence.

### Kill a stuck training run remotely

```bash
lc ssh -- "pkill -f 'python.*train' || true; nvidia-smi"
```

### Use a persistent filesystem to avoid re-uploading data

```bash
lc filesystems
lc up --auto --filesystem my-data-fs --wait-ready
# Mounted at /lambda/nfs/my-data-fs/ inside the VM by default
```

Filesystems are region-scoped — you can only mount one whose region matches the instance's region, and **a filesystem can only be attached at launch** (there is no attach-to-running-instance endpoint). Filter `lc images --region <region>` and `lc types` accordingly. This repo's `tapes` volume is pinned to `us-southeast-1`; mounting it means accepting whatever GPU has capacity *there*, so it is only worth it when the round re-reads the 256px shards (RUNBOOK, "Lambda tapes volume").

## Detached launch pattern

To launch a long-running command over SSH without holding the connection open:

```bash
ssh -n -o StrictHostKeyChecking=no ubuntu@$IP \
  "cd ~/proj && (stdbuf -oL bash -c 'export WANDB_API_KEY=$KEY && python -u train.py' \
    < /dev/null > ~/train.log 2>&1 & exit 0) < /dev/null > /dev/null 2>&1"
```

The outer `< /dev/null > /dev/null 2>&1` is what lets `ssh` disconnect immediately. Without it, `nohup … &` still leaves fds 1/2 wired to the SSH pipe and the connection hangs for the lifetime of the job.

## Wrapping for a project

For a real ML project you typically want one command that does *upload + install + launch + log + pull + restore*. Don't put that logic in this skill — it's project-specific. Instead, build a thin project-local CLI on top of `lambda_cli.py`:

```python
from pathlib import Path
import subprocess, sys
REPO = Path(__file__).resolve().parents[1]
SKILL = REPO / ".claude/skills/lambda-cloud/scripts/lambda_cli.py"

def lc(*args, capture=False):
    return subprocess.run([sys.executable, str(SKILL), *args],
                          capture_output=capture, text=True, check=True)

# Then your project's deploy.py composes: lc("up","--auto","--wait-ready"),
# scp -r src/ ubuntu@$ip:~/proj/, ssh ... pip install ..., etc.
```

**This repo's worked example is `scripts/cloud.py`** — it loads `.env`, shims the skill CLI through `lc()`/`lc_json()`, and adds `sync` / `setup` / `collect` / `pipeline` / `pull` / `logs` on top. Read it before writing any new deploy logic; `RUNBOOK.md` documents the operational rules around it (which box to pick, monitoring, teardown timing). A second consumer lives at `scripts/cloud.py` in the `space-audio` project — it still expects the skill under `~/.claude/skills/`, so it needs re-pointing (or its own copy) after this move.

The pretty-print subcommands (`status`, `types`, …) print tables, not JSON. Wrappers that need structured data should go through `raw` — that's what `lc_json()` in `scripts/cloud.py` does.

## Full command list

Every subcommand of `scripts/lambda_cli.py`. `--api-key` is global (else `$LAMBDA_API_KEY`).

| Command | Flags | What it does |
|---|---|---|
| `status` | — | Table of running instances: id, name, type, region, status, ip |
| `types` | `--gpu <substr>`, `--available-only` | Instance types with GPU count, RAM, price, arch, and regions with capacity **right now** |
| `images` | `--family`, `--region` | OS images; IDs are region-scoped, so always filter by region |
| `regions` | — | All regions with human-readable locations |
| `keys` | — | Registered SSH key names (launch needs exactly one, by name) |
| `filesystems` | — | Persistent NFS volumes: name, region, mount point, in-use flag |
| `firewall` | — | Legacy global inbound rules |
| `up` | `--auto`, `--type`, `--region`, `--ssh-key`, `--name`, `--hostname`, `--image-family`, `--quantity`, `--filesystem` (repeatable), `--wait`, `--wait-ready` | Launch an instance. `--auto` walks the GPU preference; `--wait` polls for capacity; `--wait-ready` blocks until SSH answers |
| `down` | `--id` \| `--name` \| `--all` | Terminate. With no flag, terminates the sole running instance (errors on 0 or >1) |
| `ip` | `--id`, `--name` | Print just the IP — the one to use in shell substitution |
| `ssh` | `--id`, `--name`, `--user`, trailing `-- <cmd>` | Interactive shell, or a one-shot remote command |
| `raw` | `<METHOD> <path>`, `--body <json>` | Escape hatch for any endpoint the CLI doesn't wrap. Prints JSON |
| `spec` | `[endpoint-substring]` | Path to the bundled OpenAPI spec, or grep its endpoints |

Read-only and safe: `status`, `types`, `images`, `regions`, `keys`, `filesystems`, `firewall`, `spec`, and `raw GET`. Billing-relevant: `up` (starts the meter) and `down` (stops it).

## Gotchas

Lambda Labs has well-known sharp edges that bite repeatedly. Read [gotchas.md](gotchas.md) before debugging anything that feels weird (Fortinet blocking GitHub, numba/coverage conflict, torchaudio CUDA suffix, lambda-stack-22-04 vs 24-04, GCS service-account JWT expiry, stale training processes, `pgrep -f` self-matching over ssh, image IDs being region-scoped).

## Files

- `SKILL.md` — this file
- `reference.md` — endpoint-by-endpoint reference
- `gotchas.md` — environment quirks, gathered from real failures
- `openapi.json` — Lambda Cloud API 1.10.0 spec (full)
- `scripts/lambda_cli.py` — stdlib-only Python CLI / library
