"""Collect benchmark host data outside timed intervals."""

from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[3]


def git_revision(*, required=False):
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=required,
    ).stdout.strip()


def query_gpu(fields="name,driver_version", *, required=False):
    try:
        return subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        if required:
            raise
        return ""


def host_metadata():
    """Describe the checkout running the benchmark, independent of either binary."""
    revision = git_revision()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                           cwd=ROOT, capture_output=True, text=True)
    metadata = {
        "source_revision": revision,
        "tracked_worktree_dirty": bool(dirty.stdout.strip()),
        "host_gpu_inventory": query_gpu() or "unavailable",
    }
    cache = ROOT / "build/release/CMakeCache.txt"
    if cache.is_file():
        keys = {"CMAKE_BUILD_TYPE", "USE_USD", "USE_PHYSX", "USE_CUDA_INTEROP", "IS_PYTHON_LIB", "USE_WEBGPU"}
        settings = {}
        for line in cache.read_text().splitlines():
            if ":" in line and "=" in line and line.split(":", 1)[0] in keys:
                settings[line.split(":", 1)[0]] = line.split("=", 1)[1]
        metadata["local_release_cache"] = settings
    return metadata
