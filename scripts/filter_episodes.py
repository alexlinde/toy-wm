"""Materialise a filtered copy of a collected episode set (R9 amendment #28).

Two selection modes, one per call:

  --exclude-from GATES.json --keys k1[,k2...]   (one --src)
      Drop the episode ids listed under those keys in the set's gate entry
      (research/artifacts/r9k_gates.json: a list of entries with a `dir` and
      id lists such as `wall_leak_ids`, `untouched_success_ids`). The entry
      is the one whose `dir` names the same directory as --src (a relative
      `dir` is read against the current working directory, as the gate
      script wrote it). Refuses when no entry or several entries match,
      when the entry's episode count differs from the set's index, when a
      key is missing from the entry, or when a listed id is not an episode
      of the set.

  --first N                                     (one or more --src, comma separated)
      Keep the first N episodes of each source in file-name order (the
      content-hash order every R9 reader uses, toy_wm/wm/windows.py
      episode_paths), merged into one directory. Refuses an id that occurs
      in two sources and a source with fewer than N episodes.

The output directory gets the kept `<id>.npz` files (hard-linked; copied
when the link crosses filesystems) and an index.json whose `episodes` rows,
`truth.rows` and `counts.total` / `counts.successes` describe exactly the
kept episodes, plus a `filtered_from` record of how it was made. The source
is never modified. Writes into <out>.partial and renames at the end, and
refuses an existing --out.

usage:
  python scripts/filter_episodes.py --src runs/r9/arr/top_dist \
      --exclude-from research/artifacts/r9k_gates.json \
      --keys wall_leak_ids,untouched_success_ids --out runs/r9/arr_use/top_dist
  python scripts/filter_episodes.py --src runs/r9/arr0/s0_wall,runs/r9/arr0/s0_top \
      --first 200 --out runs/r9m/e_arr
"""

import argparse
import errno
import glob
import hashlib
import json
import os
import shutil
import sys


def load_index(d: str) -> dict:
    path = os.path.join(d, "index.json")
    if not os.path.isfile(path):
        raise SystemExit(f"{d}: no index.json")
    with open(path) as f:
        return json.load(f)


def truth_rows_aligned(idx: dict, d: str) -> list:
    """The truth rows, checked to align one-to-one with the episode rows by
    scene hash; [] when the index has no truth table."""
    rows = (idx.get("truth") or {}).get("rows")
    if rows is None:
        return []
    eps = idx["episodes"]
    if len(rows) != len(eps) or any(t["scene_hash"] != e["scene_hash"]
                                    for t, e in zip(rows, eps)):
        raise SystemExit(f"{d}: truth rows do not align with episode rows")
    return rows


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def gate_entry(gates: list, src: str) -> dict:
    want = os.path.realpath(src)
    hits = [g for g in gates if os.path.realpath(g["dir"]) == want]
    if len(hits) != 1:
        raise SystemExit(f"{src}: {len(hits)} gate entries name this "
                         "directory (need exactly one)")
    return hits[0]


def link_or_copy(src: str, dst: str) -> str:
    try:
        os.link(src, dst)
        return "link"
    except OSError as e:
        if e.errno not in (errno.EXDEV, errno.EPERM, errno.EMLINK):
            raise
    shutil.copy2(src, dst)
    return "copy"


def select_exclude(src: str, gates_path: str, keys: list) -> tuple:
    """-> (kept episode rows, kept truth rows, header, filtered_from record,
    source dir of each kept row)."""
    with open(gates_path) as f:
        gates = json.load(f)
    entry = gate_entry(gates, src)
    idx = load_index(src)
    eps = idx["episodes"]
    if entry["episodes"] != len(eps):
        raise SystemExit(f"{src}: gate entry counts {entry['episodes']} "
                         f"episodes, the index has {len(eps)}")
    ids = {e["episode_id"] for e in eps}
    drop = []
    for k in keys:
        if k not in entry:
            raise SystemExit(f"{src}: gate entry has no key {k!r}")
        for i in entry[k]:
            if i not in ids:
                raise SystemExit(f"{src}: id {i} under {k!r} is not an "
                                 "episode of this set")
            if i not in drop:
                drop.append(i)
    truth = truth_rows_aligned(idx, src)
    keep = [j for j, e in enumerate(eps) if e["episode_id"] not in drop]
    header = {k: v for k, v in idx.items()
              if k not in ("episodes", "truth", "counts")}
    header["counts_src"] = idx.get("counts")             # of the unfiltered set
    header["truth_aggregate_src"] = (idx.get("truth") or {}).get("aggregate")
    rec = {"mode": "exclude", "src": src, "gates": gates_path,
           "gates_sha256": sha256_file(gates_path), "keys": keys,
           "excluded_ids": drop, "n_src": len(eps), "n_kept": len(keep)}
    return ([eps[j] for j in keep], [truth[j] for j in keep] if truth else [],
            header, rec, [src] * len(keep))


def select_first(srcs: list, n: int) -> tuple:
    rows, truth, sources, dirs = [], [], [], []
    seen = set()
    for d in srcs:
        idx = load_index(d)
        eps = idx["episodes"]
        t = truth_rows_aligned(idx, d)
        names = sorted(os.path.basename(p)[:-4]
                       for p in glob.glob(os.path.join(d, "*.npz")))
        if len(names) < n:
            raise SystemExit(f"{d}: {len(names)} episodes, fewer than {n}")
        pos = {e["episode_id"]: j for j, e in enumerate(eps)}
        if set(pos) != set(names):
            raise SystemExit(f"{d}: index rows and .npz files differ")
        pick = names[:n]
        for i in pick:
            if i in seen:
                raise SystemExit(f"{d}: episode id {i} occurs in two sources")
            seen.add(i)
            rows.append(eps[pos[i]])
            if t:
                truth.append(t[pos[i]])
            dirs.append(d)
        sources.append({"src": d, "n_src": len(eps), "n_kept": n,
                        **{k: idx.get(k) for k in ("mode", "suite", "policy_id",
                                                   "arrange", "shake", "perturb",
                                                   "constants_hash")}})
    if truth and len(truth) != len(rows):
        raise SystemExit("some sources have truth tables and some do not")
    header = {"mode": "subset", "sources": sources}
    rec = {"mode": "first", "n_per_source": n, "order": "file name",
           "srcs": srcs, "n_kept": len(rows)}
    return rows, truth, header, rec, dirs


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--src", required=True, help="DIR, or DIR,DIR,... with --first")
    p.add_argument("--out", required=True)
    p.add_argument("--exclude-from", default=None, help="gate JSON (mode exclude)")
    p.add_argument("--keys", default=None, help="comma list of id-list keys (mode exclude)")
    p.add_argument("--first", type=int, default=None, help="N per source (mode first)")
    a = p.parse_args()
    srcs = a.src.split(",")
    if (a.first is None) == (a.exclude_from is None):
        p.error("give exactly one of --first or --exclude-from")
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists; refusing to overwrite")
    if a.exclude_from is not None:
        if not a.keys:
            p.error("--exclude-from needs --keys")
        if len(srcs) != 1:
            p.error("--exclude-from takes one --src")
        keys = [k for k in a.keys.split(",") if k]
        rows, truth, header, rec, dirs = select_exclude(srcs[0], a.exclude_from, keys)
    else:
        if a.keys is not None:
            p.error("--keys goes with --exclude-from")
        if a.first < 1:
            p.error("--first must be >= 1")
        rows, truth, header, rec, dirs = select_first(srcs, a.first)

    tmp = a.out.rstrip("/") + ".partial"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    how = {"link": 0, "copy": 0}
    for r, d in zip(rows, dirs):
        f = f"{r['episode_id']}.npz"
        s = os.path.join(d, f)
        if not os.path.isfile(s):
            raise SystemExit(f"{s}: missing episode file")
        how[link_or_copy(s, os.path.join(tmp, f))] += 1
    rec["files"] = how
    index = {**header,
             "episodes": rows,
             "counts": {"total": len(rows),
                        "successes": sum(bool(r["success"]) for r in rows)},
             "filtered_from": rec}
    if truth:
        index["truth"] = {"rows": truth}
    with open(os.path.join(tmp, "index.json"), "w") as f:
        json.dump(index, f, indent=1)
    os.rename(tmp, a.out)
    print(f"{a.out}: kept {len(rows)} episodes "
          f"({index['counts']['successes']} successes; {how['link']} linked, "
          f"{how['copy']} copied)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
