"""Archive a directory tree (e.g. runs/) to GCS with a SHA-256 manifest.

Shells out to the `gcloud storage` CLI (no google-cloud-storage dependency).

Layout: gs://BUCKET/PREFIX/<name>/v<N>/<files...> + .../v<N>/MANIFEST.json
N = max(existing v<N>) + 1, or 0. Versions are immutable; push refuses a
non-empty target prefix and uploads MANIFEST.json LAST (its presence marks a
complete version).

  manifest --root DIR --out JSON --name NAME      (local only)
  push --manifest JSON --bucket B --prefix P [--dry-run]
  verify --bucket B --prefix P --name NAME --version vN --dest DIR

House rule: no default parameter values outside argparse.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

MANIFEST_SCHEMA = 1
MANIFEST_NAME = "MANIFEST.json"
CHUNK_BYTES = 1 << 20
BATCH_FILES = 200
VERSION_RE = re.compile(r"/v(\d+)/?$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK_BYTES), b""):
            h.update(block)
    return h.hexdigest()


def scan_tree(root: Path) -> dict:
    """{relposix: {sha256, bytes}} for every file under root. Sorted.
    Symlinks and non-regular files are errors."""
    if not root.is_dir() or root.is_symlink():
        raise NotADirectoryError(f"not a real directory: {root}")
    out: dict = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        for n in sorted(dirnames) + sorted(filenames):
            p = Path(dirpath) / n
            if p.is_symlink():
                raise RuntimeError(f"symlink not allowed: {p}")
        for n in sorted(filenames):
            p = Path(dirpath) / n
            if not p.is_file():
                raise RuntimeError(f"not a regular file: {p}")
            out[p.relative_to(root).as_posix()] = {
                "sha256": sha256_file(p), "bytes": p.stat().st_size}
    return dict(sorted(out.items()))


def compare_files(expected: dict, actual: dict) -> dict:
    """Pure comparison. Returns sorted lists: missing (in expected, not actual),
    extra (in actual, not expected), mismatched (both, differing sha/bytes)."""
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    mismatched = sorted(
        k for k in set(expected) & set(actual)
        if expected[k]["sha256"] != actual[k]["sha256"]
        or expected[k]["bytes"] != actual[k]["bytes"])
    return {"missing": missing, "extra": extra, "mismatched": mismatched}


def is_clean(diff: dict) -> bool:
    return not (diff["missing"] or diff["extra"] or diff["mismatched"])


def format_diff(diff: dict) -> str:
    lines = []
    for k in ("missing", "extra", "mismatched"):
        lines.append(f"{k}: {len(diff[k])}")
        lines.extend(f"  {k}: {p}" for p in diff[k][:50])
        if len(diff[k]) > 50:
            lines.append(f"  ... and {len(diff[k]) - 50} more")
    return "\n".join(lines)


def build_manifest(root: Path, name: str, git_head: str, host: str, now: str) -> dict:
    files = scan_tree(root)
    if not files:
        raise ValueError(f"{root}: no files")
    return {
        "manifest_schema": MANIFEST_SCHEMA, "name": name, "created_utc": now,
        "git_head": git_head, "source_host": host,
        "source_root": str(root.resolve()), "n_files": len(files),
        "total_bytes": sum(v["bytes"] for v in files.values()), "files": files}


# ---- subprocess layer (mocked in tests) -----------------------------------

def run_gcloud(args: list, cwd: str | None) -> subprocess.CompletedProcess:
    return subprocess.run(["gcloud"] + args, cwd=cwd, capture_output=True, text=True)


def gcs_ls(run, url: str) -> list:
    """Read-only listing. Empty list if nothing matches; loud on other errors."""
    r = run(["storage", "ls", url], None)
    if r.returncode == 0:
        return [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    if "matched no objects" in r.stderr or "not found" in r.stderr.lower() and "404" in r.stderr:
        return []
    raise RuntimeError(f"gcloud storage ls {url} failed ({r.returncode}): {r.stderr.strip()}")


def next_version(listing: list) -> int:
    vs = [int(m.group(1)) for ln in listing if (m := VERSION_RE.search(ln))]
    return max(vs) + 1 if vs else 0


def upload_commands(files: list, dest: str) -> list:
    """List of gcloud arg lists (run with cwd=root), preserving relative paths:
    one `cp --no-clobber f1 f2 ... gs://dest/<dir>/` per directory batch."""
    by_dir: dict = {}
    for rel in files:
        d, _, _ = rel.rpartition("/")
        by_dir.setdefault(d, []).append(rel)
    cmds = []
    for d in sorted(by_dir):
        fs = sorted(by_dir[d])
        target = f"{dest}/{d}/" if d else f"{dest}/"
        for i in range(0, len(fs), BATCH_FILES):
            cmds.append(["storage", "cp", "--no-clobber"] + fs[i:i + BATCH_FILES] + [target])
    return cmds


def cmd_push(run, manifest_path: Path, bucket: str, prefix: str, dry_run: bool, out) -> int:
    man = json.loads(manifest_path.read_text())
    if man["manifest_schema"] != MANIFEST_SCHEMA:
        raise ValueError(f"unsupported manifest_schema {man['manifest_schema']}")
    name, root = man["name"], Path(man["source_root"])
    base = f"gs://{bucket}/{prefix.strip('/')}/{name}"
    n = next_version(gcs_ls(run, base + "/"))
    dest = f"{base}/v{n}"
    existing = gcs_ls(run, dest + "/")
    if existing:
        raise RuntimeError(f"target {dest}/ is non-empty ({len(existing)} entries); refusing")
    # Re-hash local files against the manifest BEFORE any upload.
    # Extras (files created under root after the manifest was taken, e.g.
    # later eval outputs) are NOT uploaded and do not block the push; every
    # manifest file must be present with a matching hash.
    diff = compare_files(man["files"], scan_tree(root))
    if diff["missing"] or diff["mismatched"]:
        raise RuntimeError("local tree does not match manifest; aborting\n" + format_diff(diff))
    if diff["extra"]:
        print(f"note: {len(diff['extra'])} local file(s) not in the manifest "
              "are ignored (not uploaded)", file=out)
    cmds = upload_commands(sorted(man["files"]), dest)
    final = ["storage", "cp", "--no-clobber", str(manifest_path.resolve()), f"{dest}/{MANIFEST_NAME}"]
    print(f"version: v{n}\ndestination: {dest}/\nn_files: {man['n_files']}\n"
          f"total_bytes: {man['total_bytes']}\nupload commands: {len(cmds)} (+ MANIFEST last)", file=out)
    if dry_run:
        print("(dry run; cwd for data commands: " + str(root) + ")", file=out)
        for c in cmds[:3]:
            shown = c if len(c) <= 8 else c[:5] + [f"... ({len(c) - 6} files)"] + c[-1:]
            print("gcloud " + " ".join(shown), file=out)
        if len(cmds) > 3:
            print(f"... {len(cmds) - 3} more cp commands, one per directory batch of <= {BATCH_FILES} files", file=out)
        print("gcloud " + " ".join(final), file=out)
        return 0
    for c in cmds:
        r = run(c, str(root))
        if r.returncode != 0:
            raise RuntimeError(f"upload failed ({r.returncode}): {r.stderr.strip()}")
    r = run(final, None)
    if r.returncode != 0:
        raise RuntimeError(f"MANIFEST upload failed: {r.stderr.strip()}")
    print(f"pushed {dest}/", file=out)
    return 0


def cmd_verify(run, bucket: str, prefix: str, name: str, version: str, dest: Path, out) -> int:
    if not re.fullmatch(r"v\d+", version):
        raise ValueError(f"bad version {version!r}")
    if dest.exists() and any(dest.iterdir()):
        raise RuntimeError(f"dest {dest} is non-empty; refusing")
    dest.mkdir(parents=True, exist_ok=True)
    src = f"gs://{bucket}/{prefix.strip('/')}/{name}/{version}"
    r = run(["storage", "rsync", "-r", src, str(dest)], None)
    if r.returncode != 0:
        raise RuntimeError(f"download failed ({r.returncode}): {r.stderr.strip()}")
    mpath = dest / MANIFEST_NAME
    if not mpath.is_file():
        raise RuntimeError(f"{MANIFEST_NAME} not found in {src}")
    man = json.loads(mpath.read_text())
    actual = scan_tree(dest)
    actual.pop(MANIFEST_NAME)
    diff = compare_files(man["files"], actual)
    if not is_clean(diff):
        print(format_diff(diff), file=out)
        return 1
    n = len(man["files"])
    print(f"verified {n}/{n} files", file=out)
    return 0


def git_head() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True, cwd=Path(__file__).resolve().parent).stdout.strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("--root", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--name", required=True)
    p = sub.add_parser("push")
    p.add_argument("--manifest", required=True)
    p.add_argument("--bucket", required=True)
    p.add_argument("--prefix", required=True)
    p.add_argument("--dry-run", action="store_true")
    v = sub.add_parser("verify")
    v.add_argument("--bucket", required=True)
    v.add_argument("--prefix", required=True)
    v.add_argument("--name", required=True)
    v.add_argument("--version", required=True)
    v.add_argument("--dest", required=True)
    a = ap.parse_args()
    if a.cmd == "manifest":
        man = build_manifest(Path(a.root), a.name, git_head(), socket.gethostname(),
                             datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(man, indent=1) + "\n")
        print(f"{a.out}: {man['n_files']} files, {man['total_bytes']} bytes")
        return 0
    if a.cmd == "push":
        return cmd_push(run_gcloud, Path(a.manifest), a.bucket, a.prefix, a.dry_run, sys.stdout)
    return cmd_verify(run_gcloud, a.bucket, a.prefix, a.name, a.version, Path(a.dest), sys.stdout)


if __name__ == "__main__":
    sys.exit(main())
