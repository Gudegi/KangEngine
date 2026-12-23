"""Exercise renderer comparison scheduling without a GPU or display."""

import os
from pathlib import Path
import statistics
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux /proc")
if sys.platform.startswith("linux"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/rendering"))
    import benchmark_environment
    import compare_renderer as bench


def test_detect_builds_tests_and_other_workers(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "PROC", tmp_path)
    for pid, name, args in [
        (os.getpid(), "python", "benchmark_self.py"),
        (100001, "python3.12", "benchmark_renderer.py"),
        (100002, "python", "-m\0pytest"),
        (100003, "ninja", ""),
        (100004, "python", "python/scripts/run_smokes.py"),
        (100005, "python", "python/tools/kangengine_editor\0test_scene"),
        (100006, "python", "python/tools/benchmark_renderer.py"),
        (100007, "render_backend_", ""),
        (100009, "python", "python/examples/smoke/sim/fixed_update_gpu_stress.py"),
    ]:
        proc = tmp_path / str(pid)
        proc.mkdir()
        (proc / "comm").write_text(name)
        (proc / "cmdline").write_text(f"{name}\0{args}\0")
        (proc / "exe").symlink_to("render_backend_smoke")
    (tmp_path / "100008").mkdir()
    assert bench.active_jobs(100001) == {
        "pytest", "ninja", "run_smokes.py", "benchmark_renderer.py", "render_backend_smoke",
        "fixed_update_gpu_stress.py",
    }


def test_wait_for_jobs_records_conflicts_and_times_out(monkeypatch):
    jobs = iter([{"ninja"}, {"pytest"}, set()])
    monkeypatch.setattr(bench.time, "sleep", lambda _: None)
    monkeypatch.setattr(bench, "active_jobs", lambda: next(jobs))
    assert bench.wait_for_jobs() == ["ninja", "pytest"]

    monkeypatch.setattr(bench, "active_jobs", lambda: {"ninja"})
    monkeypatch.setattr(bench, "IDLE_TIMEOUT", 0)
    with pytest.raises(TimeoutError, match="ninja"):
        bench.wait_for_jobs()


def test_gpu_query_unavailable(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(subprocess, "run", missing)
    assert not bench.gpu_status()
    with pytest.raises(FileNotFoundError):
        benchmark_environment.query_gpu(required=True)


def test_gpu_load_is_recorded_without_waiting_or_retrying(tmp_path, monkeypatch):
    worker = tmp_path / "benchmark.py"
    worker.write_text("""
from pathlib import Path
import sys
Path(sys.argv[-1]).write_text('{"metadata":{"output":"temporary"}}')
""")
    readings = iter(["95, 2400", "100, 2600"])
    monkeypatch.setattr(bench, "BENCHMARK", worker)
    monkeypatch.setattr(bench, "WATCHED", ())
    monkeypatch.setattr(bench, "query_gpu", lambda fields: next(readings))
    monkeypatch.setattr(bench, "active_jobs", lambda pid=None: set())
    _, (attempt,) = bench.measure(tmp_path, [], None)
    assert attempt["gpu_before"] == [{"utilization_pct": 95, "clock_mhz": 2400}]
    assert attempt["gpu_after"] == [{"utilization_pct": 100, "clock_mhz": 2600}]
    assert not attempt["waited_for"] and not attempt["conflicts"]


def test_snapshot_survives_relink_and_python_edits(tmp_path, monkeypatch):
    package = tmp_path / "python/kangengine"
    package.mkdir(parents=True)
    tools = tmp_path / "python/tools"
    tools.mkdir()
    (tools / "benchmark_renderer.py").write_text("original")
    (package / "_core.py").write_text("original")
    current = package / "_kangengine.so"
    current.write_bytes(b"candidate")
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    monkeypatch.setattr(bench, "PACKAGE", package)
    monkeypatch.setattr(bench, "CURRENT", current)
    source = tmp_path / "old.so"
    source.write_bytes(b"baseline")
    directory = tmp_path / "snapshot"
    builds = bench.snapshot(directory, source)
    source.write_bytes(b"replaced")
    current.write_bytes(b"replaced")
    (package / "_core.py").write_text("changed")
    (tools / "benchmark_renderer.py").write_text("changed")
    assert builds["baseline"]["sha256"] != builds["candidate"]["sha256"]
    assert (directory / bench.BENCHMARK).read_text() == "original"
    for side in builds:
        copy = directory / side / "kangengine"
        assert (copy / current.name).read_bytes() == side.encode()
        assert (copy / "_core.py").read_text() == "original"


def result(ms):
    return {
        "metadata": {"renderer_settings": {"scene_msaa": "4"}, "measured_at": str(ms)},
        "completed_interval": {"mean_ms": ms, "image_std": 1, "image_shape": [480, 640, 3],
                               "coverage": "draw"},
    }


def test_abba_uses_independent_run_medians(tmp_path, monkeypatch):
    values = iter([1, 2, 3, 2, 2, 3, 4, 40])
    order = []

    def measure(directory, options, cpu):
        order.append(directory.name)
        return result(next(values)), []

    monkeypatch.setattr(bench, "measure", measure)
    case = bench.compare(tmp_path, [], 2, None)
    assert order == ["baseline", "candidate", "candidate", "baseline"] * 2
    assert case["median_ms"] == {"baseline": 2, "candidate": 3}
    assert case["change_pct"] == 50
    assert case["stddev_ms"]["baseline"] == statistics.stdev([1, 2, 2, 40])


@pytest.mark.parametrize("section, key, value", [
    ("completed_interval", "image_shape", [720, 1280, 3]),
    ("completed_interval", "coverage", "capture"),
    ("metadata", "renderer_settings", {"scene_msaa": "1"}),
])
def test_reject_mismatched_measurements(tmp_path, monkeypatch, section, key, value):
    changed = result(2)
    changed[section][key] = value
    runs = iter([result(1), changed])
    monkeypatch.setattr(bench, "measure", lambda *args: (next(runs), []))
    with pytest.raises(RuntimeError, match=key):
        bench.compare(tmp_path, [], 1, None)


def test_discard_overlap_and_changed_build_and_propagate_failure(tmp_path, monkeypatch):
    worker = tmp_path / "benchmark.py"
    worker.write_text("""
from pathlib import Path
import sys
output = Path(sys.argv[-1])
stamp = Path(__file__).with_suffix(".stamp")
if not stamp.exists():
    stamp.touch()
    sys.exit(0)
output.write_text('{"metadata":{"output":"temporary"},"clean":true}')
""")
    monkeypatch.setattr(bench, "WATCHED", (worker.with_suffix(".stamp"),))
    monkeypatch.setattr(bench, "BENCHMARK", worker)
    monkeypatch.setattr(bench, "gpu_status", list)
    monkeypatch.setattr(bench, "active_jobs", lambda pid=None: set())
    result, attempts = bench.measure(tmp_path, [], None)
    assert result["clean"] and len(attempts) == 2
    assert attempts[0]["conflicts"] and not attempts[1]["conflicts"]

    monkeypatch.setattr(bench, "MAX_ATTEMPTS", 1)
    monkeypatch.setattr(bench, "active_jobs", lambda pid=None: {"pytest"} if pid else set())
    with pytest.raises(RuntimeError, match="No clean measurement"):
        bench.measure(tmp_path, [], None)
    worker.write_text("raise SystemExit(3)")
    with pytest.raises(subprocess.CalledProcessError) as failure:
        bench.measure(tmp_path, [], None)
    assert failure.value.returncode == 3
