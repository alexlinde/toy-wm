"""The box session's queue, shared by the r9t_*_jobs.py job generators (first
written for R9 amendment #28; that session's own plan is at tag wm-v2).

  cmd_preflight  diff every planned command's flags against its CLI's --help (required
                 args present, no unknown flag, choice values legal)
  cmd_run        the queue: jobs start when their dependencies are done and a slot is free
  cmd_manifest   sha256 of every checkpoint and JSON under the output roots
  cmd_verify     (on the VM, after the pull) the pulled files against that manifest

Devices are LOGICAL CARDS, each mapped to a device string (`cuda:3`, or `cpu` for the dry
run), so a card's bookkeeping does not depend on the string. A training job holds its card
alone; every other GPU job takes slots on any card whose training is finished (or that
never had one). Host jobs (CPU collection, set building) run in a separate pool.

Queue rules (RUNBOOK chain rules): a job whose `done` file exists is skipped; a job whose
`out` exists without `done` is a partial run and is deleted and re-run, but only under the
roots given by --own (anything else is refused as partial); a job whose dependency failed
is BLOCKED and never started (no stage runs on missing inputs); status lines are appended
to the status file; the final line of the queue is <QUEUE_TAG>_DONE or <QUEUE_TAG>_FAILED
<names>. SIGTERM / SIGINT to the queue terminate its children by PID and fail the queue."""
import datetime
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import time

HELDOUT, RECOVERY = "suites/suite_f5_heldout_v1.json", "suites/suite_f5_recovery_v1.json"
DEV_SMALL = "suites/suite_f5_dev_small_v1.json"
DISTURB = ["--shake-count", "3", "--shake-speed", "16", "--shake-window", "60",
           "--perturb-bursts", "2", "--perturb-len", "4", "--perturb-motion", "0.8",
           "--perturb-grip-prob", "0.3", "--perturb-window", "60"]
QUEUE_TAG = "R9M_QUEUE"   # sentinel prefix of the queue's last line; each importer sets its own


def stamp() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def n_episodes(d: str) -> int:
    with open(os.path.join(d, "index.json")) as f:
        return len(json.load(f)["episodes"])


def spec_frames(spec: str) -> tuple:
    d, n = (spec.rsplit("@", 1)[0], int(spec.rsplit("@", 1)[1])) if "@" in spec else (spec, None)
    with open(os.path.join(d, "index.json")) as f:
        rows = json.load(f)["episodes"]
    if n is not None:
        if len(rows) < n:
            raise SystemExit(f"{spec}: {len(rows)} episodes, fewer than {n}")
        rows = rows[:n]
    return len(rows), sum(r["T"] + 1 for r in rows)     # frames = T + 1 per episode


def trimmed_suite(src: str, n: str, state: str) -> str:
    if n == "all":
        return src
    with open(src) as f:
        s = json.load(f)
    s["scenes"] = s["scenes"][: int(n)]
    os.makedirs(os.path.join(state, "suites"), exist_ok=True)
    out = os.path.join(state, "suites", f"{os.path.basename(src)[:-5]}_first{n}.json")
    with open(out, "w") as f:
        json.dump(s, f)
    return out


# ---------------------------------------------------------------- preflight
def _strip_brackets(s: str) -> str:
    prev = None
    while prev != s:
        prev, s = s, re.sub(r"\[[^\[\]]*\]", " ", s)
    return s


def cli_key(cmd: list) -> tuple:
    if cmd[1] == "-m":
        return tuple(cmd[:3]), 3
    if len(cmd) > 2 and not cmd[2].startswith("-"):
        return tuple(cmd[:3]), 3      # script + subcommand
    return tuple(cmd[:2]), 2


def help_spec(key: tuple) -> dict:
    r = subprocess.run([*key, "--help"], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"{' '.join(key)} --help failed:\n{r.stderr[-2000:]}")
    txt = r.stdout
    usage = txt.split("\n\n")[0]
    req = re.findall(r"(--[A-Za-z0-9-]+)", _strip_brackets(usage))
    allf = set(re.findall(r"(--[A-Za-z0-9-]+)", txt))
    choices = {f: {x.strip() for x in c.split(",")}
               for f, c in re.findall(r"(--[A-Za-z0-9-]+)\s+\{([^}]*)\}", usage)}
    return {"required": set(req) - {"--help"}, "all": allf, "choices": choices}


def cmd_preflight(a) -> int:
    with open(a.plan) as f:
        jobs = json.load(f)["jobs"]
    specs, bad = {}, []
    for j in jobs:
        key, n0 = cli_key(j["cmd"])
        if key not in specs:
            specs[key] = help_spec(key)
            print(f"{' '.join(key[1:])}: required {sorted(specs[key]['required'])}")
        sp = specs[key]
        args = j["cmd"][n0:]
        flags = [x for x in args if x.startswith("--")]
        for f in sp["required"] - set(flags):
            bad.append(f"{j['name']}: missing required {f}")
        for f in set(flags) - sp["all"]:
            bad.append(f"{j['name']}: unknown flag {f}")
        for i, x in enumerate(args[:-1]):
            if x in sp["choices"] and args[i + 1] not in sp["choices"][x] and "{" not in args[i + 1]:
                bad.append(f"{j['name']}: {x} {args[i + 1]} not in {sorted(sp['choices'][x])}")
    for b in bad:
        print("PREFLIGHT_FAIL", b)
    print("PREFLIGHT_OK" if not bad else f"PREFLIGHT_FAILED {len(bad)}")
    return 0 if not bad else 1


# ---------------------------------------------------------------- run (the queue)
def _under(path: str, roots: list) -> bool:
    p = os.path.realpath(path)
    return any(p == r or p.startswith(r + os.sep) for r in roots)


def _resolve(tok: str, dev: str) -> str:
    tok = tok.replace("{dev}", dev)
    m = re.fullmatch(r"\{cat:(.+)\}", tok)
    if m:
        with open(m.group(1)) as f:
            return f.read().strip()
    return tok


def _pace_hours(p: dict) -> float:
    """Projected hours of a training from its SECOND logged window's steps/s (the first
    window carries torch.compile's warm-up), or -1 while there is no second row."""
    if not os.path.isfile(p["log"]):
        return -1.0
    rows = []
    with open(p["log"]) as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("step", 0) > 0 and r.get(p["field"], 0) > 0:
                rows.append(r)
    if len(rows) < 2:
        return -1.0
    return p["steps"] / float(rows[1][p["field"]]) / 3600


def cmd_run(a) -> int:
    with open(a.plan) as f:
        plan = json.load(f)
    devs, jobs = plan["devices"], plan["jobs"]
    own = [os.path.realpath(r) for r in a.own.split(",")]
    os.makedirs(a.logs, exist_ok=True)
    stf = open(a.status, "a")

    def say(msg):
        stf.write(f"{msg} {stamp()}\n")
        stf.flush()

    by = {j["name"]: j for j in jobs}
    for j in jobs:
        j["weight"] = min(int(j["weight"]), a.card_slots)
    state = {}          # name -> pending | running | done | failed | blocked
    for j in jobs:
        state[j["name"]] = "done" if os.path.exists(j["done"]) else "pending"
        if state[j["name"]] == "done":
            say(f"SKIP {j['name']}")
    running = {}        # name -> (Popen, fh, card or None, t0)
    stages = sorted({j["stage"] for j in jobs})
    stage_said = set()
    for s in stages:
        if all(state[j["name"]] == "done" for j in jobs if j["stage"] == s):
            stage_said.add(s)
    killed = {"sig": None}

    def on_signal(signum, _frame):
        killed["sig"] = signum
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    def card_use(c):
        return sum(by[n]["weight"] for n, (_, _, cc, _) in running.items() if cc == c)

    def reserved(c):     # a training is pending or running on card c
        return any(j["res"] == f"pin:{c}" and state[j["name"]] in ("pending", "running")
                   for j in jobs)

    def launch(j, card):
        dev = devs[card] if card is not None else "cpu"
        cmd = [_resolve(t, dev) for t in j["cmd"]]
        if os.path.exists(j["out"]):
            if not _under(j["out"], own):
                say(f"FAIL {j['name']} partial output outside the owned roots: {j['out']}")
                state[j["name"]] = "failed"
                return
            shutil.rmtree(j["out"]) if os.path.isdir(j["out"]) else os.remove(j["out"])
            say(f"RERUN {j['name']} (partial output removed)")
        for p in (j["out"] + ".partial",):
            if os.path.isdir(p) and _under(p, own):
                shutil.rmtree(p)
        fh = open(os.path.join(a.logs, f"{j['name']}.log"), "w")
        fh.write(f"# {stamp()} card={card} dev={dev}\n# {' '.join(cmd)}\n")
        fh.flush()
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=a.root)
        running[j["name"]] = (proc, fh, card, time.time())
        state[j["name"]] = "running"
        say(f"START {j['name']} pid={proc.pid} card={card} dev={dev}")

    try:
        while True:
            if killed["sig"] is not None:
                for n, (proc, fh, _, _) in running.items():
                    proc.terminate()
                for n, (proc, fh, _, _) in running.items():
                    try:
                        proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    fh.close()
                    state[n] = "failed"
                say(f"{QUEUE_TAG}_FAILED killed by signal {killed['sig']}")
                return 1
            # finished jobs
            for n in list(running):
                proc, fh, card, t0 = running[n]
                rc = proc.poll()
                if rc is None:
                    p = by[n]["pace"]
                    if p and p.get("max_h") and p.get("checked") is None:
                        h = _pace_hours(p)
                        if h >= 0:
                            p["checked"] = h
                            say(f"PACE {n} projected_hours={h:.2f} max={p['max_h']}")
                            if h > float(p["max_h"]):
                                proc.kill()
                                say(f"KILL {n} slow (projected {h:.2f} h > {p['max_h']})")
                    continue
                fh.close()
                del running[n]
                mins = (time.time() - t0) / 60
                if rc == 0 and os.path.exists(by[n]["done"]):
                    state[n] = "done"
                    say(f"FINISH {n} {mins:.1f} min")
                else:
                    state[n] = "failed"
                    say(f"FAIL {n} rc={rc} done_present={os.path.exists(by[n]['done'])} "
                        f"{mins:.1f} min (log {a.logs}/{n}.log)")
            # blocked
            changed = True
            while changed:
                changed = False
                for j in jobs:
                    if state[j["name"]] == "pending" and \
                            any(state[d] in ("failed", "blocked") for d in j["after"]):
                        state[j["name"]] = "blocked"
                        bad = [d for d in j["after"] if state[d] in ("failed", "blocked")]
                        say(f"BLOCKED {j['name']} (needs {','.join(bad)})")
                        changed = True
            for s in stages:
                if s not in stage_said and all(state[j["name"]] in ("done", "failed", "blocked")
                                               for j in jobs if j["stage"] == s):
                    nd = sum(state[j["name"]] == "done" for j in jobs if j["stage"] == s)
                    nt = sum(1 for j in jobs if j["stage"] == s)
                    say(f"STAGE {s} {'done' if nd == nt else 'ended'} {nd}/{nt}")
                    stage_said.add(s)
            # launch
            for j in jobs:
                if state[j["name"]] != "pending" or any(state[d] != "done" for d in j["after"]):
                    continue
                if len(running) >= a.max_procs:
                    break
                n_host = sum(1 for n in running if by[n]["res"] == "host")
                n_any = sum(1 for n in running if by[n]["res"] == "any")
                if j["res"] == "host":
                    if n_host < a.host_slots:
                        launch(j, None)
                elif j["res"].startswith("pin:"):
                    c = int(j["res"][4:])
                    if card_use(c) == 0:
                        launch(j, c)
                elif n_any < a.max_any:
                    free = [(a.card_slots - card_use(c), c) for c in range(len(devs))
                            if not reserved(c) and a.card_slots - card_use(c) >= j["weight"]]
                    if free:
                        launch(j, max(free)[1])
            pend = [n for n, s in state.items() if s == "pending"]
            with open(a.progress + ".tmp", "w") as f:
                cnt = {s: sum(1 for v in state.values() if v == s)
                       for s in ("done", "running", "pending", "failed", "blocked")}
                f.write(f"{stamp()} " + " ".join(f"{k}={v}" for k, v in cnt.items()) + "\n")
                for n, (_, _, card, t0) in sorted(running.items()):
                    f.write(f"  running {n} card={card} {(time.time() - t0) / 60:.1f} min\n")
            os.replace(a.progress + ".tmp", a.progress)
            if not running and not pend:
                break
            if not running and pend:
                say(f"{QUEUE_TAG}_FAILED stuck: nothing runs and {len(pend)} jobs cannot start "
                    f"(e.g. {pend[0]})")
                return 1
            time.sleep(a.poll_s)
    except BaseException as e:
        say(f"{QUEUE_TAG}_FAILED runner aborted ({type(e).__name__}: {e})")
        for proc, fh, _, _ in running.values():
            proc.terminate()
        raise
    bad = [n for n, s in state.items() if s in ("failed", "blocked")]
    if bad:
        say(f"{QUEUE_TAG}_FAILED {len(bad)} jobs: {','.join(bad)}")
        return 1
    say(f"{QUEUE_TAG}_DONE")
    return 0


# ---------------------------------------------------------------- manifest
def cmd_manifest(a) -> int:
    rows = {}
    for root in a.roots.split(","):
        for dp, _, fs in os.walk(root):
            for fn in sorted(fs):
                if fn.endswith((".pt", ".json")) and fn != "MANIFEST.json":
                    p = os.path.join(dp, fn)
                    h = hashlib.sha256()
                    with open(p, "rb") as f:
                        for b in iter(lambda: f.read(1 << 20), b""):
                            h.update(b)
                    rows[p] = {"sha256": h.hexdigest(), "bytes": os.path.getsize(p)}
    with open(a.out, "w") as f:
        json.dump({"written": stamp(), "n_files": len(rows), "files": rows}, f, indent=1)
    print(f"manifest: {len(rows)} files -> {a.out}")
    return 0


def cmd_verify(a) -> int:
    """Local check of a pulled tree against the box's manifest. --map OLD=NEW rewrites a path
    prefix (e.g. runs/r9/arr_use=runs/r9m/arr_use_box); a manifest path under a --skip prefix is
    not checked."""
    with open(a.manifest) as f:
        rows = json.load(f)["files"]
    maps = [m.split("=", 1) for m in a.map.split(",") if m]
    skip = [s for s in a.skip.split(",") if s]
    ok, bad, skipped = 0, [], 0
    for p, r in rows.items():
        if any(p.startswith(s) for s in skip):
            skipped += 1
            continue
        q = p
        for old, new in maps:
            if q.startswith(old):
                q = new + q[len(old):]
        if not os.path.isfile(q):
            bad.append(f"missing {q}")
            continue
        h = hashlib.sha256()
        with open(q, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        if h.hexdigest() != r["sha256"]:
            bad.append(f"sha256 differs {q}")
        else:
            ok += 1
    for b in bad[:50]:
        print(b)
    print(f"verified {ok}/{len(rows) - skipped} files ({skipped} skipped, {len(bad)} bad)")
    return 0 if not bad else 1
