"""Arm-parallel job runner for R6 box chains (RUNBOOK: arm-parallel by
default; per-item resume guards; log sentinel contract).

A plan is a JSON list of jobs: {"name", "cmd": [argv...], "done": path,
"out": path}. A job whose `done` file exists is SKIPPED (per-item guard).
A job whose `out` exists WITHOUT `done` is a partial run: the runner
refuses it loudly (R6 RL runs do not resume mid-run; delete `out` to
re-run — that is the re-run contract). Up to --concurrency jobs run at
once; each job's stdout+stderr goes to <log_dir>/<name>.log. The run log
is truncated at start, carries dated markers, and ends with exactly one
terminal sentinel: R6_JOBS_DONE or R6_JOBS_FAILED: <names>.
"""

import argparse
import datetime
import json
import os
import subprocess
import sys
import time


def stamp() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S")


def classify(job: dict) -> str:
    """'skip' | 'partial' | 'run' — pure function of the filesystem."""
    if os.path.exists(job["done"]):
        return "skip"
    if os.path.exists(job["out"]):
        return "partial"
    return "run"


def main() -> int:
    p = argparse.ArgumentParser(description="R6 arm-parallel job runner")
    p.add_argument("--plan", required=True)
    p.add_argument("--concurrency", type=int, required=True)
    p.add_argument("--log", required=True)
    p.add_argument("--poll-s", type=float, default=2.0,
                   help="seconds between job-status polls (tests: small)")
    a = p.parse_args()
    jobs = json.load(open(a.plan))
    for j in jobs:
        for k in ("name", "cmd", "done", "out"):
            if k not in j:
                raise ValueError(f"job missing {k!r}: {j}")
    log_dir = os.path.splitext(a.log)[0] + "_jobs"
    os.makedirs(log_dir, exist_ok=True)
    logf = open(a.log, "w")

    def log(msg: str) -> None:
        logf.write(f"[{stamp()}] {msg}\n")
        logf.flush()

    pending, failed = [], []
    for j in jobs:
        c = classify(j)
        if c == "skip":
            log(f"SKIP {j['name']} (done file present)")
        elif c == "partial":
            log(f"PARTIAL {j['name']}: {j['out']} exists without {j['done']}")
            failed.append(j["name"])
        else:
            pending.append(j)
    running = {}
    try:
        while pending or running:
            while pending and len(running) < a.concurrency:
                j = pending.pop(0)
                fh = open(os.path.join(log_dir, f"{j['name']}.log"), "w")
                proc = subprocess.Popen(j["cmd"], stdout=fh,
                                        stderr=subprocess.STDOUT)
                running[j["name"]] = (proc, fh, j)
                log(f"START {j['name']} pid={proc.pid}")
            for name in list(running):
                proc, fh, j = running[name]
                rc = proc.poll()
                if rc is None:
                    continue
                fh.close()
                del running[name]
                if rc == 0 and os.path.exists(j["done"]):
                    log(f"FINISH {name}")
                else:
                    log(f"FAIL {name} rc={rc} done_present="
                        f"{os.path.exists(j['done'])}")
                    failed.append(name)
            time.sleep(a.poll_s)
    except BaseException as e:  # emit the FAILED sentinel on any abort
        log(f"R6_JOBS_FAILED: runner aborted ({type(e).__name__}: {e})")
        raise
    if failed:
        log(f"R6_JOBS_FAILED: {','.join(failed)}")
        return 1
    log("R6_JOBS_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
