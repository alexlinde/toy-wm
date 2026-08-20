#!/usr/bin/env python3
"""Lambda Cloud CLI — project-agnostic wrapper around the Lambda Cloud REST API.

Stdlib only. Reads `LAMBDA_API_KEY` from the environment (or `--api-key`).

Quick examples:
    lambda_cli.py status
    lambda_cli.py types --gpu h100
    lambda_cli.py images --family lambda-stack-24-04 --region us-east-1
    lambda_cli.py up --auto --wait                     # first available preferred GPU
    lambda_cli.py up --type gpu_1x_h100_sxm5 --region us-east-1
    lambda_cli.py ip --name my-instance
    lambda_cli.py ssh                                   # ssh into the only/last instance
    lambda_cli.py down --all
    lambda_cli.py raw GET /api/v1/regions               # generic escape hatch

Defaults overridable via env vars:
    LAMBDA_API_KEY              required
    LAMBDA_SSH_KEY_NAME         default for --ssh-key on `up`
    LAMBDA_INSTANCE_NAME        default for --name on `up` (else "lambda-instance")
    LAMBDA_IMAGE_FAMILY         default --image-family (else "lambda-stack-24-04")
    LAMBDA_GPU_PREFERENCE       comma-separated preference list for --auto
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API_BASE = "https://cloud.lambda.ai/api/v1"
RATE_LIMIT_SLEEP = 1.0  # 1 req/s general; launch has its own 12s limit
LAUNCH_RATE_LIMIT_SLEEP = 12.0

DEFAULT_GPU_PREFERENCE = [
    "gpu_1x_h100_sxm5",
    "gpu_1x_h100_pcie",
    "gpu_1x_a100_sxm4",
    "gpu_1x_a100",
    "gpu_8x_h100_sxm5",
    "gpu_8x_a100_80gb_sxm4",
    # gh200 omitted: ARM64, many wheels missing
]
DEFAULT_IMAGE_FAMILY = "lambda-stack-24-04"
DEFAULT_INSTANCE_NAME = "lambda-instance"

SSH_OPTS = ["-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=10"]


# ─────────────────────────────── HTTP ──────────────────────────────

def _api_key(args: argparse.Namespace) -> str:
    key = getattr(args, "api_key", None) or os.environ.get("LAMBDA_API_KEY", "")
    if not key:
        sys.exit("LAMBDA_API_KEY not set. Add it to your env or pass --api-key.")
    return key


def request(method: str, path: str, *, api_key: str,
            data: dict | None = None, params: dict | None = None) -> dict:
    """Make a single API request. Returns the JSON-decoded body."""
    url = f"{API_BASE}{path}" if path.startswith("/") else f"{API_BASE}/{path}"
    if params:
        url = f"{url}?{urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})}"
    auth = base64.b64encode(f"{api_key}:".encode()).decode()
    headers = {
        "Authorization": f"Basic {auth}",
        "Accept": "application/json",
        "User-Agent": "lambda-cli/1.0",
    }
    body = None
    if data is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(data).encode()

    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        raw = e.read().decode() if e.fp else ""
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            sys.exit(f"Lambda API error {e.code} {method} {path}: {raw}")
    except urllib.error.URLError as e:
        sys.exit(f"Network error: {e}")


def get_data(method: str, path: str, *, api_key: str,
             data: dict | None = None, params: dict | None = None):
    """Wrapper that returns `resp['data']` and surfaces errors clearly."""
    resp = request(method, path, api_key=api_key, data=data, params=params)
    if "error" in resp:
        err = resp["error"]
        sys.exit(f"Lambda API error: {err.get('code', '?')}: {err.get('message', '?')}")
    return resp.get("data")


# ─────────────────────────────── Helpers ───────────────────────────

def find_instance(api_key: str, *, instance_id: str | None = None,
                  name: str | None = None) -> dict | None:
    """Find one instance by id, by name, or — if neither given — return the
    only running instance (None if 0 or >1)."""
    instances = get_data("GET", "/instances", api_key=api_key) or []
    if instance_id:
        return next((i for i in instances if i["id"] == instance_id), None)
    if name:
        return next((i for i in instances if i.get("name") == name), None)
    if len(instances) == 1:
        return instances[0]
    return None


def gpu_count_from_type(itype: str) -> int:
    m = re.search(r"gpu_(\d+)x_", itype or "")
    return int(m.group(1)) if m else 1


def fmt_table(rows: list[list[str]], headers: list[str]):
    if not rows:
        print("  (none)")
        return
    cols = list(zip(*([headers] + rows)))
    widths = [max(len(str(c)) for c in col) for col in cols]
    line = "  ".join(str(h).ljust(w) for h, w in zip(headers, widths))
    print(line)
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print("  ".join(str(c).ljust(w) for c, w in zip(r, widths)))


# ─────────────────────────────── Commands ──────────────────────────

def cmd_status(args):
    instances = get_data("GET", "/instances", api_key=_api_key(args)) or []
    rows = [
        [
            i["id"][:12],
            i.get("name", "") or "",
            i.get("instance_type", {}).get("name", ""),
            i.get("region", {}).get("name", ""),
            i.get("status", ""),
            i.get("ip", "") or "",
        ]
        for i in instances
    ]
    fmt_table(rows, ["id", "name", "type", "region", "status", "ip"])


def cmd_types(args):
    api_key = _api_key(args)
    types_data = get_data("GET", "/instance-types", api_key=api_key) or {}
    rows = []
    for tname, info in sorted(types_data.items()):
        regions = info.get("regions_with_capacity_available", [])
        if args.gpu and args.gpu.lower() not in tname.lower():
            continue
        if args.available_only and not regions:
            continue
        itype = info.get("instance_type", {})
        spec = itype.get("specs", {})
        gpus = spec.get("gpus", "?")
        # NB: `memory_gib` is system RAM, not VRAM. VRAM only appears as prose
        # inside `gpu_description` (e.g. "H100 (80 GB SXM5)").
        sys_ram = spec.get("memory_gib", "?")
        arch = itype.get("architecture", "?")
        price = itype.get("price_cents_per_hour", "?")
        avail = ", ".join(r["name"] for r in regions) or "-"
        rows.append([tname, str(gpus), arch, f"{sys_ram}GiB", f"${price}c/h", avail])
    fmt_table(rows, ["type", "gpus", "arch", "sys_ram", "price", "regions w/ capacity"])


def cmd_images(args):
    images = get_data("GET", "/images", api_key=_api_key(args)) or []
    rows = []
    for img in images:
        if args.family and img.get("family") != args.family:
            continue
        if args.region and img.get("region", {}).get("name") != args.region:
            continue
        rows.append([
            img.get("id", "")[:12],
            img.get("family", ""),
            img.get("version", ""),
            img.get("region", {}).get("name", ""),
            img.get("description", "")[:60],
        ])
    fmt_table(rows, ["id", "family", "version", "region", "description"])


def cmd_regions(args):
    regions = get_data("GET", "/regions", api_key=_api_key(args)) or []
    rows = [[r.get("name", ""), r.get("description", "")] for r in regions]
    fmt_table(rows, ["name", "description"])


def cmd_keys(args):
    keys = get_data("GET", "/ssh-keys", api_key=_api_key(args)) or []
    rows = [[k.get("id", "")[:12], k.get("name", ""), (k.get("public_key", "") or "")[:50] + "…"] for k in keys]
    fmt_table(rows, ["id", "name", "public_key"])


def cmd_filesystems(args):
    fss = get_data("GET", "/file-systems", api_key=_api_key(args)) or []
    rows = [[f.get("id", "")[:12], f.get("name", ""), f.get("region", {}).get("name", ""),
             f.get("mount_point", "") or "", f.get("is_in_use", "")] for f in fss]
    fmt_table(rows, ["id", "name", "region", "mount", "in_use"])


def cmd_up(args):
    api_key = _api_key(args)
    ssh_key = args.ssh_key or os.environ.get("LAMBDA_SSH_KEY_NAME", "")
    if not ssh_key:
        sys.exit("--ssh-key required (or set LAMBDA_SSH_KEY_NAME)")
    name = args.name or os.environ.get("LAMBDA_INSTANCE_NAME", DEFAULT_INSTANCE_NAME)
    image_family = args.image_family or os.environ.get("LAMBDA_IMAGE_FAMILY", DEFAULT_IMAGE_FAMILY)

    if args.auto:
        prefs_str = os.environ.get("LAMBDA_GPU_PREFERENCE", "")
        prefs = [s.strip() for s in prefs_str.split(",") if s.strip()] or DEFAULT_GPU_PREFERENCE
        candidates = _resolve_candidates(api_key, prefs, args.region)
        if not candidates and not args.wait:
            sys.exit("No capacity in preferred GPU types. Pass --wait to poll.")
        while not candidates and args.wait:
            print(f"  {time.strftime('%H:%M:%S')} no capacity, sleeping 60s")
            time.sleep(60)
            candidates = _resolve_candidates(api_key, prefs, args.region)
    else:
        if not args.type or not args.region:
            sys.exit("Provide --type and --region, or use --auto.")
        candidates = [(args.type, args.region)]

    last_err = ""
    while candidates:
        for itype, region in candidates:
            image_id = _resolve_image_id(api_key, image_family, region)
            if not image_id:
                print(f"  Skipping {itype}/{region}: image '{image_family}' not in this region.")
                continue
            print(f"  Launching {itype} in {region} with {image_family} ({image_id[:8]}…)")
            payload = {
                "region_name": region,
                "instance_type_name": itype,
                "ssh_key_names": [ssh_key],
                "name": name,
                "quantity": args.quantity,
                "image": {"id": image_id},
            }
            if args.filesystem:
                payload["file_system_names"] = args.filesystem
            if args.hostname:
                payload["hostname"] = args.hostname
            resp = request("POST", "/instance-operations/launch",
                           api_key=api_key, data=payload)
            ids = resp.get("data", {}).get("instance_ids", [])
            if ids:
                inst_id = ids[0]
                print(f"  Instance ID: {inst_id}")
                if args.wait_ready:
                    _wait_ssh_ready(api_key, inst_id)
                else:
                    print("  Pass --wait-ready to poll until SSH is up.")
                return
            last_err = resp.get("error", {}).get("message", json.dumps(resp))
            print(f"  Declined ({itype}/{region}): {last_err}")
            time.sleep(LAUNCH_RATE_LIMIT_SLEEP)
        if not args.auto or not args.wait:
            sys.exit(f"All candidates declined. Last: {last_err}")
        print("  All candidates declined, re-checking capacity in 60s")
        time.sleep(60)
        candidates = _resolve_candidates(api_key, prefs, args.region)


def _resolve_candidates(api_key: str, prefs: list[str], region: str | None) -> list[tuple[str, str]]:
    types_data = get_data("GET", "/instance-types", api_key=api_key) or {}
    out = []
    for t in prefs:
        for r in types_data.get(t, {}).get("regions_with_capacity_available", []):
            if region and r["name"] != region:
                continue
            out.append((t, r["name"]))
    return out


def _resolve_image_id(api_key: str, family: str, region: str) -> str | None:
    """NEWEST build of `family` in `region` — never the first listing match.

    The /images list is NOT version-ordered and the order differs per
    region: on 2026-08-15 us-south-2 listed lambda-stack-24-04 build
    24.4.3-1722 (driver 570) before 24.4.4-2141 (driver 580), so
    first-match booted a stale image whose driver cannot run torch
    cu130 wheels (CPU-fallback trap; cost one 2xH100 launch), while
    us-east-1 happened to list newest-first and always worked.
    """
    images = get_data("GET", "/images", api_key=api_key) or []

    def vkey(img):
        parts = re.split(r"[.\-]", str(img.get("version", "")))
        return tuple(int(p) if p.isdigit() else -1 for p in parts)

    matches = [img for img in images
               if img.get("family") == family
               and img.get("region", {}).get("name") == region]
    if not matches:
        return None
    return max(matches, key=vkey).get("id")


def _wait_ssh_ready(api_key: str, instance_id: str, max_attempts: int = 40):
    print("  Waiting for boot + SSH (3-5 min)...")
    for attempt in range(max_attempts):
        time.sleep(15)
        inst = find_instance(api_key, instance_id=instance_id)
        if not inst:
            continue
        ip = inst.get("ip")
        if not ip:
            print(f"  [{attempt+1}/{max_attempts}] still booting ({inst.get('status','?')})")
            continue
        r = subprocess.run(
            ["ssh", *SSH_OPTS, "-o", "ConnectTimeout=5",
             f"ubuntu@{ip}", "echo ready"],
            capture_output=True, check=False, text=True,
        )
        if r.returncode == 0:
            print(f"  Ready: ssh ubuntu@{ip}")
            return
        print(f"  [{attempt+1}/{max_attempts}] ip={ip} but SSH not yet open")
    sys.exit("Timed out waiting for SSH.")


def cmd_down(args):
    api_key = _api_key(args)
    if args.all:
        instances = get_data("GET", "/instances", api_key=api_key) or []
        ids = [i["id"] for i in instances]
    elif args.id:
        ids = [args.id]
    elif args.name:
        inst = find_instance(api_key, name=args.name)
        if not inst:
            sys.exit(f"No instance named {args.name!r}")
        ids = [inst["id"]]
    else:
        inst = find_instance(api_key)
        if not inst:
            sys.exit("Multiple/zero instances; use --id, --name, or --all.")
        ids = [inst["id"]]
    if not ids:
        print("No instances to terminate.")
        return
    print(f"Terminating: {ids}")
    request("POST", "/instance-operations/terminate", api_key=api_key,
            data={"instance_ids": ids})
    print("  Termination requested.")


def cmd_ip(args):
    api_key = _api_key(args)
    inst = find_instance(api_key, instance_id=args.id, name=args.name)
    if not inst:
        sys.exit("Instance not found (use --id or --name).")
    if not inst.get("ip"):
        sys.exit(f"Instance {inst['id']} has no IP yet (status={inst.get('status')}).")
    print(inst["ip"])


def cmd_ssh(args):
    api_key = _api_key(args)
    inst = find_instance(api_key, instance_id=args.id, name=args.name)
    if not inst or not inst.get("ip"):
        sys.exit("No reachable instance found.")
    ip = inst["ip"]
    user = args.user or "ubuntu"
    extra = args.extra or []
    os.execvp("ssh", ["ssh", *SSH_OPTS, f"{user}@{ip}", *extra])


def cmd_firewall(args):
    api_key = _api_key(args)
    rules = get_data("GET", "/firewall-rules", api_key=api_key) or []
    rows = [[r.get("protocol", ""), r.get("port_range", ""),
             r.get("source_network", ""), r.get("description", "")] for r in rules]
    fmt_table(rows, ["protocol", "ports", "source", "description"])


def cmd_raw(args):
    api_key = _api_key(args)
    method = args.method.upper()
    path = args.path if args.path.startswith("/") else f"/{args.path}"
    data = json.loads(args.body) if args.body else None
    resp = request(method, path, api_key=api_key, data=data)
    print(json.dumps(resp, indent=2))


def cmd_spec(args):
    """Print the path to the bundled OpenAPI spec, or pretty-print part of it."""
    spec_path = Path(__file__).resolve().parent.parent / "openapi.json"
    if not args.endpoint:
        print(spec_path)
        return
    if not spec_path.exists():
        sys.exit(f"OpenAPI spec missing at {spec_path}")
    spec = json.loads(spec_path.read_text())
    paths = spec.get("paths", {})
    matches = [p for p in paths if args.endpoint in p]
    for p in sorted(matches):
        print(f"\n=== {p} ===")
        for method, op in paths[p].items():
            if method not in ("get", "post", "put", "patch", "delete"):
                continue
            summary = op.get("summary", "")
            print(f"  {method.upper():6} {summary}")
            if op.get("description"):
                desc = op["description"].strip().split("\n")[0]
                print(f"         {desc[:100]}")


# ─────────────────────────────── CLI ───────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--api-key", help="Lambda API key (else $LAMBDA_API_KEY)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="List running instances").set_defaults(func=cmd_status)

    p = sub.add_parser("types", help="List instance types and capacity")
    p.add_argument("--gpu", help="Substring filter (e.g. h100, a100)")
    p.add_argument("--available-only", action="store_true", help="Only show types with capacity now")
    p.set_defaults(func=cmd_types)

    p = sub.add_parser("images", help="List available OS images")
    p.add_argument("--family", help="Filter by image family (e.g. lambda-stack-24-04)")
    p.add_argument("--region", help="Filter by region (e.g. us-east-1)")
    p.set_defaults(func=cmd_images)

    sub.add_parser("regions", help="List regions").set_defaults(func=cmd_regions)
    sub.add_parser("keys", help="List SSH keys").set_defaults(func=cmd_keys)
    sub.add_parser("filesystems", help="List persistent filesystems").set_defaults(func=cmd_filesystems)
    sub.add_parser("firewall", help="List inbound firewall rules").set_defaults(func=cmd_firewall)

    p = sub.add_parser("up", help="Launch an instance")
    p.add_argument("--auto", action="store_true",
                   help="Pick the first available type from $LAMBDA_GPU_PREFERENCE (or built-in default)")
    p.add_argument("--type", help="Instance type, e.g. gpu_1x_h100_sxm5")
    p.add_argument("--region", help="Region, e.g. us-east-1")
    p.add_argument("--ssh-key", help="SSH key name (else $LAMBDA_SSH_KEY_NAME)")
    p.add_argument("--name", help="Instance name (else $LAMBDA_INSTANCE_NAME or 'lambda-instance')")
    p.add_argument("--hostname", help="Hostname inside the VM")
    p.add_argument("--image-family", help=f"Image family (else $LAMBDA_IMAGE_FAMILY or {DEFAULT_IMAGE_FAMILY!r})")
    p.add_argument("--quantity", type=int, default=1)
    p.add_argument("--filesystem", action="append", help="Filesystem to mount (repeatable)")
    p.add_argument("--wait", action="store_true", help="Poll capacity until something is available")
    p.add_argument("--wait-ready", action="store_true", help="After launch, poll until SSH is reachable")
    p.set_defaults(func=cmd_up)

    p = sub.add_parser("down", help="Terminate instance(s)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--id", help="Instance id")
    g.add_argument("--name", help="Instance name")
    g.add_argument("--all", action="store_true", help="Terminate all running instances")
    p.set_defaults(func=cmd_down)

    p = sub.add_parser("ip", help="Print the IP of an instance")
    p.add_argument("--id"); p.add_argument("--name")
    p.set_defaults(func=cmd_ip)

    p = sub.add_parser("ssh", help="ssh into an instance (uses ubuntu@ by default)")
    p.add_argument("--id"); p.add_argument("--name")
    p.add_argument("--user", default="ubuntu")
    p.add_argument("extra", nargs=argparse.REMAINDER, help="Extra args / remote command")
    p.set_defaults(func=cmd_ssh)

    p = sub.add_parser("raw", help="Make a raw API call (escape hatch)")
    p.add_argument("method", help="HTTP method (GET/POST/...)")
    p.add_argument("path", help="API path, e.g. /api/v1/regions or /regions")
    p.add_argument("--body", help="Request body as JSON string")
    p.set_defaults(func=cmd_raw)

    p = sub.add_parser("spec", help="Show path to bundled OpenAPI spec, or grep its endpoints")
    p.add_argument("endpoint", nargs="?", help="Substring to filter endpoints")
    p.set_defaults(func=cmd_spec)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
