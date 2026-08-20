# Lambda Cloud API reference (v1.10.0)

Endpoint-by-endpoint reference distilled from the OpenAPI spec at `openapi.json`. For full schemas, read the spec or:

```bash
python3 scripts/lambda_cli.py spec instances     # grep endpoints by substring
```

Base URL: `https://cloud.lambda.ai/api/v1`. All endpoints require `Authorization: Bearer <KEY>` (or HTTP Basic with `<KEY>:` and empty password).

Successful responses wrap the payload in `{"data": ...}`. Errors are `{"error": {"code","message","suggestion?"}}`.

The live spec is downloadable at `https://cloud.lambda.ai/api/v1/openapi.json`. Checked 2026-08-09: it is the same version (1.10.0) with the same 24 paths / 34 operations as the bundled copy. The two differ only in schema detail — the bundle documents a few fields the served copy omits (`InstanceType.architecture`, `AuditEvent.client_ip`/`result`/`surface`, ticket `affected_devices`), and the served copy uses `solved` where the bundle says `resolved` for ticket status. The `architecture` field **is** returned by the live API, so the bundle is the better reference; only the ticket-status enum is worth double-checking before use.

## Instances

### `GET /instances` — list running instances
Returns an array of instance objects. Useful fields: `id`, `name`, `ip`, `status` (`booting|active|unhealthy|terminating|terminated`), `instance_type.name`, `region.name`, `ssh_key_names`, `file_system_names`.

### `GET /instances/{id}` — retrieve one instance
Same shape as a list element. Use this when you need fresh details (the list endpoint can lag a few seconds).

### `POST /instances/{id}` — update name / metadata
Body: `{"name": "..."}`.

### `GET /instance-types` — list types and capacity
Returns a map keyed by type name. Each value contains:

- `instance_type`: `{name, description, gpu_description, price_cents_per_hour, architecture, specs:{vcpus,memory_gib,storage_gib,gpus}}`
- `regions_with_capacity_available`: `[{name, description}, ...]`

`architecture` is `x86_64` or `arm64` — the machine-readable version of the gh200 gotcha. `specs.memory_gib` is **system RAM, not VRAM**; VRAM only appears as prose inside `gpu_description` (e.g. `"H100 (80 GB SXM5)"`).

This is the source of truth for "what can I launch right now" — capacity churns by the minute. The full catalogue as of 2026-08-09 (24 types, price in $/h):

| Family | Types | 1× price |
|---|---|---|
| H100 | `gpu_1x_h100_sxm5` (80 GB), `gpu_2x_`, `gpu_4x_`, `gpu_8x_h100_sxm5`, `gpu_1x_h100_pcie` | 4.29 sxm5 / 3.29 pcie |
| B200 | `gpu_1x_b200_sxm6`, `gpu_2x_`, `gpu_8x_b200_sxm6` | 6.99 |
| A100 | `gpu_1x_a100` (40 GB), `gpu_1x_a100_sxm4`, `gpu_2x_`, `gpu_4x_`, `gpu_8x_a100`, `gpu_8x_a100_80gb_sxm4` | 1.99 |
| A6000 | `gpu_1x_a6000`, `gpu_2x_`, `gpu_4x_a6000` | 1.09 |
| Other GPU | `gpu_1x_a10` (1.29), `gpu_1x_rtx6000` (0.69), `gpu_8x_v100` / `gpu_8x_v100_n` (6.32), `gpu_1x_gh200` (2.29, **arm64**) | — |
| CPU-only | `cpu_4x_general`, `cpu_4x_generalx` | 0.20 |

For this project the live choice is `gpu_1x_a100_sxm4` (eval/planner sessions) vs `gpu_1x_h100_sxm5` (training arcs), scaling to multi-GPU when a round warrants it — see RUNBOOK "Which box".

### `POST /instance-operations/launch` — create instance
Rate limit: **1 request per 12 s, max 5/min**. Body:

```json
{
  "region_name": "us-east-1",
  "instance_type_name": "gpu_1x_h100_sxm5",
  "ssh_key_names": ["my-key"],
  "name": "training-run-1",
  "quantity": 1,
  "image": {"id": "<image-id-for-this-region>"},
  "file_system_names": ["my-data"],
  "hostname": "headnode1"
}
```

`image` accepts either `{"id": "..."}` (region-scoped, look up via `/images`) or `{"family": "lambda-stack-24-04"}`. Returns `{"data":{"instance_ids":["..."]}}`.

### `POST /instance-operations/terminate`
Body: `{"instance_ids": ["...", "..."]}`. Idempotent.

### `POST /instance-operations/restart`
Body: `{"instance_ids": ["..."]}`. Reboots in place; ip and id are preserved.

## Images

### `GET /images` — list available OS images
Each image has `id`, `family` (e.g. `lambda-stack-24-04`, `ubuntu-22-04-lts`), `version`, `region.name`, `description`. **Image IDs are unique per (family, region)** — always filter by region before picking an ID.

## SSH keys

### `GET /ssh-keys`, `POST /ssh-keys`, `DELETE /ssh-keys/{id}`
`POST` body: `{"name": "...", "public_key": "ssh-ed25519 AAAA..."}` (or `{"name":"..."}` to have Lambda generate one and return the private key in the response — only chance to capture it). Launches require **exactly one** SSH key by name.

## Filesystems

Persistent NFS-style storage, scoped to a region. Mounted under `/lambda/nfs/<name>/` by default.

### `GET /file-systems` — list
Note: this endpoint is `file-systems` (hyphen). The other three use `filesystems` (no hyphen). Yes, really.

### `POST /filesystems` — create
Body: `{"name": "...", "region_name": "..."}`.

### `DELETE /filesystems/{id}`
Fails if the filesystem is currently mounted (`is_in_use: true`).

To attach at launch, pass `file_system_names: ["..."]` in the launch payload.

## Firewall

Two systems coexist:

### Legacy global rules — `GET /firewall-rules`, `PUT /firewall-rules`
Apply to **all** instances in the account. `PUT` *replaces* the entire ruleset. Each rule: `{protocol, port_range, source_network, description}`.

### Newer per-ruleset model
- `GET /firewall-rulesets` — list
- `POST /firewall-rulesets` — create
- `GET/PATCH/DELETE /firewall-rulesets/{id}`
- `GET /firewall-rulesets/global`, `PATCH /firewall-rulesets/global`

Use rulesets if you want different inbound policies per group of instances.

## Regions

### `GET /regions` — list available regions
Each: `{name, description}`. The 18 live as of 2026-08-09 — treat the endpoint, not this table, as authoritative:

| US | Elsewhere |
|---|---|
| `us-east-1` Virginia · `us-east-2` / `us-east-3` Washington DC | `europe-central-1` Germany |
| `us-west-1` California · `us-west-2` Arizona · `us-west-3` Utah | `asia-northeast-1` Osaka · `asia-northeast-2` Tokyo |
| `us-midwest-1` Illinois · `us-midwest-2` Ohio | `asia-south-1` India |
| `us-south-1` / `us-south-2` / `us-south-3` Texas | `me-west-1` Israel |
| `us-southeast-1` Georgia | `australia-east-1` Sydney |

This project's `tapes` filesystem lives in `us-southeast-1`, which pins any run that mounts it to that region.

## Audit

### `GET /audit-events` — paginated list
Use `page_token` from the previous response to walk pages. Returns events for create/delete/launch/terminate operations; useful for billing reconciliation.

## Support tickets

- `GET /tickets`, `POST /tickets` — list and create
- `GET /tickets/{id}`, `PATCH /tickets/{id}` — read and update
- `GET /tickets/{id}/attachments`, `POST /tickets/{id}/attachments` — list and initiate upload
- `POST /tickets/{id}/attachments/{aid}/complete` — finalize multipart upload
- `GET /tickets/{id}/attachments/{aid}/download` — get a signed download URL
- `DELETE /tickets/{id}/attachments/{aid}`

`severity` is `sev_1` … `sev_4`; `request_type` is `incident` or `request`.

## Webhooks (outgoing, not an endpoint)

Lambda can POST `ticket.created`, `ticket.status_changed`, `ticket.resolved` events to a URL you register. Events are signed with a Bearer token in the `Authorization` header — verify it before trusting the payload.
