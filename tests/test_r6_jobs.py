"""Fixture runs of the R6 job runner's paths: success, skip, partial
refusal, failure (RUNBOOK: fixture-run every chain path before a box)."""

import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNNER = os.path.join(REPO, "scripts", "r6_jobs.py")


def _job(tmp, name, ok):
    out = os.path.join(tmp, name)
    done = os.path.join(out, "DONE")
    body = (f"import os; os.makedirs({out!r}, exist_ok=True); "
            + (f"open({done!r}, 'w').write('x')" if ok else "raise SystemExit(3)"))
    return {"name": name, "cmd": [sys.executable, "-c", body],
            "done": done, "out": out}


def _run(tmp, jobs):
    plan = os.path.join(tmp, "plan.json")
    json.dump(jobs, open(plan, "w"))
    log = os.path.join(tmp, "run.log")
    rc = subprocess.run([sys.executable, RUNNER, "--plan", plan,
                         "--concurrency", "2", "--log", log,
                         "--poll-s", "0.05"]).returncode
    return rc, open(log).read()


def test_success_then_skip(tmp_path):
    t = str(tmp_path)
    jobs = [_job(t, "a", True), _job(t, "b", True), _job(t, "c", True)]
    rc, log = _run(t, jobs)
    assert rc == 0 and log.strip().endswith("R6_JOBS_DONE")
    assert log.count("FINISH") == 3
    rc, log = _run(t, jobs)                     # resume: all skipped
    assert rc == 0 and log.count("SKIP") == 3 and "START" not in log


def test_partial_refused_and_failure_reported(tmp_path):
    t = str(tmp_path)
    good, bad, part = _job(t, "good", True), _job(t, "bad", False), \
        _job(t, "part", True)
    os.makedirs(part["out"])                    # partial: out without done
    rc, log = _run(t, [good, bad, part])
    assert rc == 1
    assert "PARTIAL part" in log and "FAIL bad" in log and "FINISH good" in log
    last = log.strip().splitlines()[-1]
    assert "R6_JOBS_FAILED:" in last and "bad" in last and "part" in last
    assert log.count("R6_JOBS_") == 1           # exactly one sentinel
