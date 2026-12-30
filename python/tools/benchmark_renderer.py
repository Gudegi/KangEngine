"""Fixed renderer workloads with optional native CPU/GPU pass capture.

Run with PYTHONPATH=python python python/tools/benchmark_renderer.py --output result.json.
Headless OpenGL uses a hidden GLFW window. Headless WebGPU needs no display.
Use rendering/compare_renderer.py for guarded ABBA runs against a saved build.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import statistics
import tempfile
import time

import kangengine as ke
import numpy as np

from rendering.benchmark_environment import host_metadata


class FixtureApp(ke.App):
    update_fixture = None

    def pre_render(self):
        if self.update_fixture is not None:
            self.update_fixture()


def camera_capture(app, args, frame_metadata):
    """Include camera rendering, post-processing and synchronous RGB readback."""
    from kangengine_editor.rendering.render_output import RenderOutput

    app.set_video_recording_resolution(args.width, args.height)
    output = RenderOutput(app, app._video_capture)
    for _ in range(args.warmup):
        output._camera_output(app)

    elapsed = []
    start = time.perf_counter()
    for _ in range(args.samples):
        before = time.perf_counter()
        pixels = output._camera_output(app)
        elapsed.append((time.perf_counter() - before) * 1000)
    duration = time.perf_counter() - start
    if pixels.shape != (args.height, args.width, 3):
        raise RuntimeError(f"Unexpected camera image size {pixels.shape}")
    coverage = "camera_render_postprocess_rgb_readback"
    result = make_result(args, elapsed, {
        "renderer_settings": frame_metadata,
        "pacing": "synchronous_capture", "wall_coverage": coverage,
    })
    result["completed_interval"] = completed_interval(args.samples, duration, pixels, coverage)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphics-backend", choices=("opengl", "webgpu"),
                        help="Override the native backend for this platform.")
    parser.add_argument("--fixture", choices=("static", "external_cpu", "dynamic_geometry", "camera"),
                        default="static", help="Camera enables UI and captures the grid at the requested RGB size.")
    parser.add_argument("--instances", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--samples", type=int, default=120)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--vsync", action="store_true")
    parser.add_argument("--windowed", action="store_true")
    parser.add_argument("--ui", action="store_true")
    parser.add_argument("--profiler", action="store_true")
    parser.add_argument("--wait-complete", action="store_true",
                        help="Read the output at measurement boundaries to include GPU completion.")
    parser.add_argument("--fit-camera", action="store_true", help="Frame the entire instance grid.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.instances, args.samples, args.width, args.height) <= 0 or args.warmup < 0:
        parser.error("counts and dimensions must be positive; warmup must be nonnegative")
    if args.samples > 240 and args.profiler:
        parser.error("native history currently retains at most 240 frames")

    backend = {"opengl": ke.render.BackendType.OPENGL,
               "webgpu": ke.render.BackendType.WEBGPU}.get(args.graphics_backend)
    if args.fixture == "camera":
        if args.profiler:
            parser.error("camera capture does not record the frame profiler")
        args.ui = True

    app = FixtureApp()
    app.initialize(width=args.width, height=args.height, hide_ui=not args.ui,
                   headless=not args.windowed, graphics_backend_type=backend)
    try:
        if app.should_close():
            raise RuntimeError("renderer fixture closed during initialization")
        args.graphics_backend = app.graphics_backend_type.name.lower()
        app.set_vsync(enabled=args.vsync)
        result = cube_grid(app, args)
    finally:
        app.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["wall_ms"]))


def cube_grid(app, args):
    renderer: ke.render.Renderer = app.get_renderer()
    material: ke.material.VertexColorMaterial = app.create_standard_materials().common
    mesh: ke.scene.MeshData = ke.scene.Prim.create_rectangle_data(0.1, 0.1, 0.1)
    side = math.ceil(math.sqrt(args.instances))
    if args.fit_camera:
        extent = max(1.0, side * 0.15)
        app.set_camera_view(position=[extent * 0.6, extent, extent * 0.8], target=[0, 0, 0])
    transforms = np.tile(np.eye(4, dtype=np.float32), (args.instances, 1, 1))
    transforms[:, 3, 0] = (np.arange(args.instances) % side - side / 2) * 0.15
    transforms[:, 3, 2] = (np.arange(args.instances) // side - side / 2) * 0.15
    batch = None
    if args.fixture != "external_cpu":
        views = []
        for i in range(args.instances):
            view = app.scene.add_mesh(f"/fixture/mesh_{i}", mesh, material=material)
            view.prim.set_local_translation(ke.Vec3(*transforms[i, 3, :3]))
            views.append(view)
        if args.fixture == "dynamic_geometry":
            # Shared mesh stays the bind/source resource; only GPU geometry changes.
            source = np.array([[v.x, v.y, v.z] for v in mesh.vertices], dtype=np.float32)
            positions = source.copy()
            tick = 0

            def update_geometry():
                nonlocal tick
                positions[:, 1] = source[:, 1] * (1 + 0.1 * math.sin(tick * 0.03))
                views[0].update_geometry(positions=positions)
                tick += 1

            app.update_fixture = update_geometry
    else:
        batch = app.scene.add_mesh(
            "/fixture/batch", mesh, material=material,
            transform_source=ke.render.TransformSource.EXTERNAL_BUFFER)
        batch.set_transform_buffer(transforms)

    # Capture actual settings outside the timed interval, then warm up normally.
    renderer.set_profiler_enabled(enabled=True)
    app.draw_frame()
    frame_metadata = dict(renderer.latest_frame_profile().metadata)
    renderer.set_profiler_enabled(enabled=args.profiler)
    if args.fixture == "camera":
        return camera_capture(app, args, frame_metadata)

    elapsed = []
    for i in range(args.warmup + args.samples):
        if i == args.warmup:
            if args.wait_complete:
                app.read_rgb_pixels()
            interval_start = time.perf_counter()
        app.process_events()
        start = time.perf_counter()
        if batch is not None:
            transforms[:, 3, 1] = math.sin(i * 0.03) * 0.1
            batch.set_transform_buffer(transforms)
        app.draw_frame()
        if i >= args.warmup:
            elapsed.append((time.perf_counter() - start) * 1000)

    # A single final readback drains prior rendering without serializing every frame.
    drain_start = time.perf_counter()
    if args.wait_complete:
        pixels = app.read_rgb_pixels()
    interval_end = time.perf_counter()

    result = make_result(args, elapsed, {
        "pacing": "direct_draw_frame", "renderer_settings": frame_metadata,
        "gpu_timing": "pass_timestamps" if renderer.profiler_capabilities.pass_timestamps else "unsupported",
        "gpu_external_timestamps": renderer.profiler_capabilities.external_timestamps,
        "wall_coverage": "fixture_update_and_draw_frame",
        "external_cpu_generation": "outside_native_frame",
    })
    if args.profiler:
        renderer.set_profiler_enabled(enabled=False)
        deadline = time.monotonic() + 2.0
        drain_frames = 0
        while drain_frames < 240 and time.monotonic() < deadline:
            if all(f.finalized for f in renderer.frame_profile_history()):
                break
            app.process_events()
            app.draw_frame()
            drain_frames += 1
            time.sleep(0.001)
        result["metadata"]["gpu_drain_frames"] = drain_frames
        with tempfile.TemporaryDirectory(prefix="kang-profile-") as directory:
            raw = Path(directory) / "native.json"
            renderer.export_profile_json(path=str(raw), max_frames=args.samples)
            result["native_profile"] = json.loads(raw.read_text())
            result["metadata"]["pending_gpu_frames"] = sum(
                not f["finalized"] for f in result["native_profile"]["frames"])
    if args.wait_complete:
        result["completed_interval"] = completed_interval(
            args.samples, interval_end - interval_start, pixels,
            "events_update_draw_and_final_rgb_readback; not_display_latency")
        result["completed_interval"]["final_readback_ms"] = (interval_end - drain_start) * 1000
    return result


def completed_interval(samples, duration, pixels, coverage):
    return {
        "mean_ms": duration * 1000 / samples, "fps": samples / duration,
        "coverage": coverage, "image_shape": list(pixels.shape), "image_std": float(pixels.std()),
    }


def make_result(args, elapsed, metadata):
    headless_mode = "windowless" if args.graphics_backend == "webgpu" else "hidden_glfw"
    result = {"schema_version": 1, "metadata": vars(args) | metadata | {
        "output": str(args.output), "python": platform.python_version(), "workload": "cube_grid",
        "headless_mode": "windowed" if args.windowed else headless_mode,
        "measured_at": datetime.now(timezone.utc).isoformat(),
    }, "wall_ms": {"mean": statistics.mean(elapsed), "median": statistics.median(elapsed),
                   "p95": sorted(elapsed)[math.ceil(len(elapsed) * 0.95) - 1],
                   "min": min(elapsed), "max": max(elapsed)}, "raw_wall_ms": elapsed}
    if not os.environ.get("KANGENGINE_BENCHMARK_WORKER"):
        result["metadata"].update(host_metadata())
    return result


if __name__ == "__main__":
    main()
