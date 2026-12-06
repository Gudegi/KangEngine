"""Compare Python SceneGraph updates with CPU ExternalBuffer batch updates.

Requires matplotlib. Run from the repository root with PYTHONPATH=python.
Writes measured JSON and a comparison PNG under output/scenegraph-vs-externalbuffer,
named scenegraph_vs_externalbuffer_YYYYMMDD_HHMMSS (Asia/Seoul).
"""

import argparse
from datetime import datetime
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import kangengine as ke
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
COUNTS = (100, 1000, 4000, 16000)
REPEATS = 5
WARMUP = 80
SAMPLES = 320
POSE_FRAMES = 8
WIDTH, HEIGHT = 960, 640
COLORS = {"scenegraph": "#087f8c", "external": "#b65d14"}
LABELS = {"scenegraph": "SceneGraph", "external": "ExternalBuffer"}


def summary(values):
    return {
        "median": statistics.median(values), "mean": statistics.mean(values),
        "p95": float(np.percentile(values, 95)), "min": min(values), "max": max(values),
    }


def initialize():
    app = ke.App()
    app.initialize(
        width=WIDTH, height=HEIGHT, hide_ui=True, headless=True,
        graphics_backend_type=ke.render.BackendType.WEBGPU,
    )
    app.set_vsync(enabled=False)
    app.set_background_color(color=(0.018, 0.024, 0.035, 1))
    return app


def poses(count):
    side = math.ceil(math.sqrt(count))
    ids = np.arange(count)
    matrices = np.tile(np.eye(4, dtype=np.float32), (POSE_FRAMES, count, 1, 1))
    matrices[:, :, 3, 0] = (ids % side - (side - 1) / 2) * 0.15
    matrices[:, :, 3, 2] = (ids // side - (side - 1) / 2) * 0.15
    for frame in range(POSE_FRAMES):
        matrices[frame, :, 3, 1] = 0.1 + 0.05 * np.sin(ids * 0.2 + frame * 0.4)
    return matrices


def fixture(app, track, count):
    matrices = poses(count)
    mesh = ke.geometry.create_cube_data(scale=0.1)
    material = app.create_pbr_material(base_color=(0.06, 0.5, 0.65, 1), roughness=0.55)
    extent = max(1.0, math.ceil(math.sqrt(count)) * 0.15)
    app.set_camera_view(
        position=[extent * 1.1, extent * 1.4, extent * 1.35], target=[0, 0, 0],
    )
    system = app.get_scene_render_system()
    if track == "scenegraph":
        views = [app.scene.add_mesh(f"/objects/item_{i:05}", mesh, material=material)
                 for i in range(count)]
        assert all(system.shares_batch(views[0].component, view.component) for view in views)
        assert system.registration_count == count
        setters = [view.prim.set_world_translation for view in views]
        vectors = [[ke.Vec3(*position) for position in frame[:, 3, :3]] for frame in matrices]

        def update(frame, version):
            for setter, position in zip(setters, vectors[frame]):
                setter(position)

    else:
        view = app.scene.add_mesh(
            "/objects/batch", mesh, material=material,
            transform_source=ke.render.TransformSource.EXTERNAL_BUFFER,
        )
        assert system.registration_count == 1

        def update(frame, version):
            view.set_transform_buffer(
                matrices[frame], version=version,
                sync_policy=ke.render.ExternalSyncPolicy.VERSIONED,
            )

    update(0, 1)
    return update


def run_worker(args):
    app = initialize()
    try:
        update = fixture(app, args.track, args.count)
        renderer = app.get_renderer()
        version = 2
        for i in range(WARMUP):
            if args.workload == "moving":
                update(i % POSE_FRAMES, version)
                version += 1
            app.draw_frame()
        app.read_rgb_pixels()

        # Pose generation, allocation, setup and profiling are outside timing.
        updates, draws, frames = [], [], []
        gc.collect()
        gc.disable()
        try:
            begin = time.perf_counter()
            for i in range(SAMPLES):
                start = time.perf_counter()
                if args.workload == "moving":
                    update(i % POSE_FRAMES, version)
                    version += 1
                applied = time.perf_counter()
                app.draw_frame()
                submitted = time.perf_counter()
                updates.append((applied - start) * 1000)
                draws.append((submitted - applied) * 1000)
                frames.append((submitted - start) * 1000)
            drain_start = time.perf_counter()
            app.read_rgb_pixels()
            end = time.perf_counter()
        finally:
            gc.enable()

        # Capture the same pose and workload counters for both tracks.
        update(0, version)
        renderer.set_profiler_enabled(enabled=True)
        for _ in range(3):
            app.draw_frame()
        profile = renderer.latest_frame_profile()
        counters = {name: getattr(profile.counters, name) for name in (
            "draw_calls", "indexed_draw_calls", "instances", "triangles",
        )}
        metadata = dict(profile.metadata)
        renderer.set_profiler_enabled(enabled=False)
        image = app.read_rgb_pixels()
        result = {
            "track": args.track, "workload": args.workload, "count": args.count,
            "update_ms": summary(updates), "draw_ms": summary(draws),
            "frame_submit_ms": summary(frames),
            "completed_frame_mean_ms": (end - begin) * 1000 / SAMPLES,
            "final_readback_ms": (end - drain_start) * 1000,
            "raw_update_ms": updates, "raw_draw_ms": draws, "raw_frame_ms": frames,
            "counters": counters, "renderer_metadata": metadata,
            "image_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
            "image_std": float(image.std()),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({k: result[k] for k in ("track", "workload", "count", "completed_frame_mean_ms")}))
    finally:
        app.close()


def plot_results(output, results):
    import matplotlib.pyplot as plt

    counts = sorted({row["count"] for row in results})
    plt.rcParams.update({
        "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    x = np.arange(len(counts))
    workloads = (
        ("moving", "All transforms updated every frame"),
        ("static", "No transform updates"),
    )
    for ax, (workload, title) in zip(axes, workloads):
        for track, offset in (("scenegraph", -0.035), ("external", 0.035)):
            samples = [
                [row["completed_frame_mean_ms"] for row in results
                 if row["count"] == count and row["workload"] == workload
                 and row["track"] == track]
                for count in counts
            ]
            medians = np.array([statistics.median(sample) for sample in samples])
            low = medians - np.array([min(sample) for sample in samples])
            high = np.array([max(sample) for sample in samples]) - medians
            ax.errorbar(
                x + offset, medians, yerr=[low, high], label=LABELS[track],
                color=COLORS[track], marker="o" if track == "scenegraph" else "s",
                linewidth=2, capsize=4, markersize=5,
            )
        ax.set_xticks(x, [f"{count:,}" for count in counts])
        ax.set_xlabel("Rendered instances")
        ax.set_ylabel("Frame interval (ms)")
        ax.set_title(title, loc="left", pad=15)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#dedede", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="upper left")
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def command_output(*command):
    return subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=True).stdout.strip()


def collect(args):
    import matplotlib

    matplotlib.use("Agg")
    started_at = datetime.now(ZoneInfo("Asia/Seoul"))
    timestamp = started_at.strftime("%Y%m%d_%H%M%S")
    filename = f"scenegraph_vs_externalbuffer_{timestamp}"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "python")
    results = []
    for repeat in range(REPEATS):
        counts = COUNTS if repeat % 2 == 0 else COUNTS[::-1]
        tracks = ("scenegraph", "external") if repeat % 2 == 0 else ("external", "scenegraph")
        for count in counts:
            for workload in ("static", "moving"):
                for track in tracks:
                    name = f"{workload}-{count}-{track}-r{repeat}"
                    path = output / "raw" / timestamp / f"{name}.json"
                    command = [sys.executable, str(Path(__file__).resolve()), "--worker",
                               "--track", track, "--workload", workload, "--count", str(count),
                               "--output", str(path)]
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.with_suffix(".log").open("w") as log:
                        subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=log, check=True)
                    result = json.loads(path.read_text())
                    result["repeat"] = repeat
                    results.append(result)
                    print(f"{name}: {result['completed_frame_mean_ms']:.3f} ms/frame", flush=True)
    for count in COUNTS:
        for workload in ("static", "moving"):
            cases = [r for r in results if r["count"] == count and r["workload"] == workload]
            assert all(r["counters"] == cases[0]["counters"] for r in cases), (count, workload)
            assert all(r["image_sha256"] == cases[0]["image_sha256"] for r in cases), (count, workload)
    metadata = {
        "revision": command_output("git", "rev-parse", "HEAD"),
        "date": started_at.isoformat(),
        "cpu": next(line.split(":", 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                    if line.startswith('model name')),
        "gpu": command_output("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"),
        "python": platform.python_version(), "platform": platform.platform(),
        "resolution": [WIDTH, HEIGHT], "renderer": "Native / WebGPU / Vulkan, windowless",
        "samples": SAMPLES, "warmup": WARMUP, "repeats": REPEATS,
        "setup_and_pose_generation_timed": False, "physics_timed": False,
        "completed_interval_includes": "Python update + draw_frame + one final RGB readback; no display latency",
        "all_track_images_identical": True, "all_track_draw_counters_identical": True,
    }
    (output / f"{filename}.json").write_text(json.dumps({
        "metadata": metadata, "results": results,
    }, indent=2) + "\n")
    image_path = output / f"{filename}.png"
    plot_results(image_path, results)
    print(image_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/scenegraph-vs-externalbuffer")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--track", choices=("scenegraph", "external"), default="scenegraph", help=argparse.SUPPRESS)
    parser.add_argument("--workload", choices=("static", "moving"), default="moving", help=argparse.SUPPRESS)
    parser.add_argument("--count", type=int, default=100, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run_worker(args)
    else:
        collect(args)


if __name__ == "__main__":
    main()
