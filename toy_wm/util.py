"""Small shared utilities: code-version stamps."""

import subprocess


def git_sha(repo_dir: str) -> str:
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_dir,
                         capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=repo_dir,
                           capture_output=True, text=True, check=True).stdout.strip()
    return sha + ("-dirty" if dirty else "")


def dep_versions() -> dict:
    import platform

    import numpy
    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "engine": "toy_wm.world.engine (owned, v2)",
        "platform": platform.platform(),
    }
