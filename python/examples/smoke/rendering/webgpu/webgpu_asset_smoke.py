"""Run the shared native asset checks on a hardware WebGPU device."""

from pathlib import Path
import runpy

import kangengine as ke


def main():
    samples = Path(__file__).resolve().parents[2] / "asset"
    cases = [
        "texture_batch", "scene_add_obj", "scene_import", "scene_import_skin",
        "asset_manager",
    ]
    if ke.scene.has_usd_support():
        cases.append("scene_import_pbr")
    for case in cases:
        check = runpy.run_path(str(samples / f"{case}_smoke.py"))["main"]
        check(graphics_backend_type=ke.render.BackendType.WEBGPU)


if __name__ == "__main__":
    main()
