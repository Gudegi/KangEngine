"""Compare two native renderer builds with the same Python code on Linux.

Run from the repository root. By default, compare OpenGL and WebGPU with UI
off and on. Pass benchmark_renderer.py options after -- for one custom case.
Each ABBA cycle launches four independent processes and waits for GPU completion.

Save python/kangengine/_kangengine.so before rebuilding. Both binaries must
support the current Python bindings. For example, after rebuilding, run

    python python/tools/rendering/compare_renderer.py --baseline /tmp/before.so --output comparison.json

Append -- --fixture camera --fit-camera --width 1920 --height 1080 to measure
the camera output path on the same cube grid. Positive change_pct means slower.
Check for other GPU workloads before starting. The runner waits for known
builds and tests. GPU utilization and clocks are recorded for reference only.
GPU readings are empty when nvidia-smi cannot report utilization.
The environment describes the checkout at launch. Build identities come from
the copied binaries. stddev_ms measures variation between independent runs.
"""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

from benchmark_environment import ROOT, host_metadata, query_gpu

sys.path.insert(0, str(ROOT / "python/scripts"))
from smoke_cases import CASES


PACKAGE = ROOT / "python/kangengine"
BENCHMARK = Path("tools/benchmark_renderer.py")
CURRENT = PACKAGE / "_kangengine.so"
WATCHED = (ROOT / "build/release/.ninja_log", ROOT / "build/smoke-logs", CURRENT)
SMOKE_COMMANDS = {Path(case.source).stem for case in CASES}
BUILD_TOOLS = {
    "cmake", "ninja", "make", "gmake", "cc1", "cc1plus", "clang", "clang++",
    "nvcc", "lto1", "ld", "ld.lld", "ctest", "pytest", "KangEngine",
}
PROC = Path("/proc")
POLL_SECONDS = 0.1
IDLE_TIMEOUT = 240
MAX_ATTEMPTS = 6


def active_jobs(worker_pid=None):
    jobs = set()
    for proc in PROC.iterdir():
        if not proc.name.isdecimal() or int(proc.name) in (os.getpid(), worker_pid):
            continue
        try:
            name = (proc / "comm").read_text().strip()
            if name.startswith("python"):
                args = (proc / "cmdline").read_bytes().split(b"\0")[1:]
                arg = next((arg for arg in args if not arg.startswith(b"-")), b"")
                name = os.fsdecode(arg).rsplit("/", 1)[-1]
                if b"benchmarks/" in arg:
                    jobs.add(name)
            elif len(name) == 15:
                # Linux truncates long executable names, including many native smokes.
                name = (proc / "exe").readlink().name
            if (name.removesuffix(".py") in SMOKE_COMMANDS or name in BUILD_TOOLS or "smoke" in name
                    or name.startswith(("benchmark", "test_"))
                    or name in ("unittest", "run_tests.py", "bench.py", "readback.py")):
                jobs.add(name)
        except OSError:
            # Processes can exit between directory enumeration and inspection.
            continue
    return jobs


def gpu_status():
    devices = []
    for line in query_gpu("utilization.gpu,clocks.gr").splitlines():
        load, clock = map(str.strip, line.split(","))
        if load.isdecimal():
            devices.append({"utilization_pct": int(load),
                            "clock_mhz": int(clock) if clock.isdecimal() else None})
    return devices


def wait_for_jobs():
    deadline = time.monotonic() + IDLE_TIMEOUT
    reasons = set()
    while True:
        busy = active_jobs()
        if not busy:
            return sorted(reasons)
        if not reasons:
            print("Waiting for", sorted(busy), flush=True)
        reasons.update(busy)
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Renderer benchmark still busy after {IDLE_TIMEOUT}s: {sorted(busy)}")
        time.sleep(1)


def stamp(path):
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def snapshot_binary(source, binary):
    before = stamp(source)
    shutil.copyfile(source, binary)
    if before != stamp(source):
        raise RuntimeError(f"Build changed while copying {source}")
    with binary.open("rb") as stream:
        return {"source": str(source), "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def snapshot(directory, baseline):
    # Both workers use the same frozen Python files, including camera tools and assets.
    ignore = shutil.ignore_patterns("__pycache__", "_kangengine.*")
    shutil.copytree(ROOT / "python/tools", directory / "tools", ignore=ignore)
    package = directory / "baseline" / PACKAGE.name
    shutil.copytree(PACKAGE, package, ignore=ignore)
    candidate = directory / "candidate" / PACKAGE.name
    shutil.copytree(package, candidate, copy_function=os.link)
    return {
        "baseline": snapshot_binary(baseline, package / CURRENT.name),
        "candidate": snapshot_binary(CURRENT, candidate / CURRENT.name),
    }


def measure(directory, options, cpu):
    attempts = []
    for attempt in range(MAX_ATTEMPTS):
        waited = wait_for_jobs()
        devices = gpu_status()
        stamps = {path: stamp(path) for path in WATCHED}
        conflicts = set()
        cpus = set()
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            output = Path(tmp) / "result.json"
            command = [sys.executable, str(directory.parent / BENCHMARK), *options,
                       "--wait-complete", "--output", str(output)]
            env = dict(os.environ, PYTHONPATH=str(directory), XDG_CONFIG_HOME=tmp,
                       KANGENGINE_BENCHMARK_WORKER="1")
            with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.DEVNULL) as worker:
                if cpu is not None:
                    os.sched_setaffinity(worker.pid, {cpu})
                while worker.poll() is None:
                    conflicts.update(active_jobs(worker.pid))
                    try:
                        # Field 39 is the last CPU used by the main thread.
                        stat = (PROC / str(worker.pid) / "stat").read_text()
                        cpus.add(int(stat.rsplit(")", 1)[1].split()[36]))
                    except (FileNotFoundError, ProcessLookupError):
                        break
                    time.sleep(POLL_SECONDS)
            if worker.returncode:
                raise subprocess.CalledProcessError(worker.returncode, command)
            conflicts.update(str(path) for path in WATCHED if stamp(path) != stamps[path])
            attempts.append({
                "gpu_before": devices, "gpu_after": gpu_status(), "cpus": sorted(cpus),
                "waited_for": waited, "conflicts": sorted(conflicts),
            })
            if not conflicts:
                result = json.loads(output.read_text())
                del result["metadata"]["output"]
                return result, attempts
            print(f"Discarded attempt {attempt + 1} due to {sorted(conflicts)}", flush=True)
    raise RuntimeError(f"No clean measurement in {MAX_ATTEMPTS} attempts")


def conditions(result):
    # Profiling completion and timestamps vary even with an identical workload.
    metadata = result["metadata"]
    interval = result["completed_interval"]
    return {
        **{key: value for key, value in metadata.items()
           if key not in ("measured_at", "gpu_drain_frames", "pending_gpu_frames")},
        "image_shape": interval["image_shape"], "coverage": interval["coverage"],
    }


def compare(directory, options, cycles, cpu):
    runs = []
    samples = {"baseline": [], "candidate": []}
    expected = None
    for side in ("baseline", "candidate", "candidate", "baseline") * cycles:
        result, attempts = measure(directory / side, options, cpu)
        interval = result["completed_interval"]
        if interval["image_std"] <= 0:
            raise RuntimeError(f"Blank {side} image for {options}")
        actual = conditions(result)
        if expected is None:
            expected = actual
        elif actual != expected:
            changed = sorted(key for key in actual.keys() | expected.keys()
                             if actual.get(key) != expected.get(key))
            raise RuntimeError(f"Inconsistent {side} run for {options}: {changed}")

        ms = interval["mean_ms"]
        samples[side].append(ms)
        runs.append({"side": side, "attempts": attempts, "result": result})
        print(f"{side} {ms:.4f} ms/frame", flush=True)

    medians = {side: statistics.median(values) for side, values in samples.items()}
    deviations = {side: statistics.stdev(values) for side, values in samples.items()}
    delta = 100 * (medians["candidate"] / medians["baseline"] - 1)
    print(f"{options} {delta:+.2f}%", flush=True)
    return {"options": options, "median_ms": medians, "stddev_ms": deviations,
            "change_pct": delta, "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", type=Path, required=True, help="Saved _kangengine.so.")
    parser.add_argument("--cycles", type=int, default=4, help="ABBA cycles per case (default 4).")
    parser.add_argument("--cpu", type=int, help="Pin to a logical CPU for a controlled rerun.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("options", nargs=argparse.REMAINDER, help="Single-case options after --.")
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("--cycles must be positive")
    if args.cpu is not None and args.cpu not in os.sched_getaffinity(0):
        parser.error("--cpu must be an available logical CPU")
    if args.options and args.options[0] != "--":
        parser.error("place benchmark options after --")
    if args.output.resolve() in (args.baseline.resolve(), CURRENT.resolve()):
        parser.error("--output would overwrite a benchmark input")

    cases = [args.options[1:]] if args.options else [
        ["--graphics-backend", backend, "--fit-camera", "--warmup", "300", "--samples", "6000", *ui]
        for backend in ("opengl", "webgpu") for ui in ([], ["--ui"])
    ]
    with Path(__file__).open() as lock, tempfile.TemporaryDirectory() as tmp:
        # Serialize comparisons without making two idle monitors wait for each other.
        fcntl.flock(lock, fcntl.LOCK_EX)
        directory = Path(tmp)
        waited = wait_for_jobs()
        builds = snapshot(directory, args.baseline.resolve())
        report = {"schema_version": 1, "builds": builds, "environment": host_metadata(),
                  "cycles": args.cycles, "cpu": args.cpu,
                  "waited_before_snapshot": waited,
                  "cases": [compare(directory, options, args.cycles, args.cpu) for options in cases]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
