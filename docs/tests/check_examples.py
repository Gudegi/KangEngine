"""Check guide sources and run selected examples from their original text."""

import argparse
import json
import os
import platform
import re
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
TIMEOUT = 60
MULTI = "simulation/MULTI_ENV.md"
PREPARE = ("simulation/RIGID_BODIES.md", "Prepare a rigid description")
DIRECT = (MULTI, "Reset and read all 16 positions")
SELECTED = ("simulation/STATE_AND_RESET.md", "Reset selected poses")
RESET = (DIRECT, PREPARE, SELECTED)
BOXES = ("scene_rendering/BROWSER_SCENE.md", "Reset the ten boxes")
CART = ("simulation/DOF_CONTROL.md", "Drive the repository cartpole")
STAIRS = (MULTI, "Different rigid sources per environment")

# Only these repository examples are executable. Never interpret shell fences.
GRAPHICS = {
    "render_prim_scene.py": [],
    "sim_world_minimal.py": [],
    "sim_world_multi_env.py": ["--num-envs", "16"],
    "debug_visualization.py": [],
    "mjcf_dof_control.py": [],
    "view_obj_scene.py": ["--obj-file", str(ROOT / "assets/objects/cup/cup.obj")],
    "view_procedural_terrain.py": [],
    "view_bvh_character.py": [],
}
NEWTON = "adapters/newton/newton_basic_shapes.py"
CUDA = "sim_gpu_contact_sensor.py"
OPTIONAL = {
    "view_motion_party.py": "external BVH, FBX and SMPL assets",
    NEWTON: "Newton and Warp",
    CUDA: "Linux/NVIDIA CUDA PhysX",
}


def sources(docs: Path):
    for path in sorted(docs.rglob("*")):
        relative = path.relative_to(docs)
        if path.suffix in {".md", ".rst"} and not {"_build", "tests"} & set(
            relative.parts
        ):
            yield path, path.read_text()


def read_examples(docs: Path):
    parser = MarkdownIt()
    blocks = {}
    includes = {}
    excerpts = 0
    failures = []
    for path, text in sources(docs):
        relative = path.relative_to(docs)
        for line, value in enumerate(text.splitlines(), 1):
            paths = re.findall(r"\bpython/(?:examples|tests)/[\w./-]+\.py\b", value)
            for name in paths:
                if not (docs.parent / name).is_file():
                    failures.append(f"{path}:{line}: missing example {name}")
            for name in re.findall(r"\bpython (?:\./)?(python/tools/[\w./-]+)", value):
                tool = docs.parent / name
                if not tool.is_file() and not (tool / "__main__.py").is_file():
                    failures.append(f"{path}:{line}: missing Python tool {name}")

        if path.suffix != ".md":
            continue
        section = ""
        tokens = parser.parse(text)
        for index, token in enumerate(tokens):
            if token.type == "heading_open":
                section = tokens[index + 1].content
            if token.type != "fence":
                continue
            key = (relative.as_posix(), section)
            if token.info == "python":
                if key not in (*RESET, STAIRS, CART, BOXES):
                    excerpts += 1
                    continue
                line = token.map[0] + 2
                if key in blocks:
                    failures.append(
                        f"{path}:{line}: ambiguous Python block under {section}"
                    )
                code = "\n" * (line - 1) + token.content
                compile(code, str(path), "exec")
                blocks[key] = path, line, code
            if token.info.startswith("{literalinclude} "):
                # MyST resolves the directive relative to the including Sphinx page.
                wrapper = (
                    path
                    if relative.parts[0] == "sphinx"
                    else docs / "sphinx/guide" / relative
                )
                source = (wrapper.parent / token.info.split()[1]).resolve()
                location = f"{path}:{token.map[0] + 1}"
                if not source.is_file():
                    failures.append(f"{location}: missing literalinclude {source}")
                    continue
                name = source.relative_to(docs.parent / "python/examples").as_posix()
                compile(source.read_text(), str(source), "exec")
                includes[name] = location

    for key in (*RESET, STAIRS, CART, BOXES):
        if key not in blocks:
            failures.append(f"{key[0]}: missing Python block under {key[1]}")
    # first_run.py checks this single-frame PNG script in a desktop session.
    reviewed = GRAPHICS.keys() | OPTIONAL.keys() | {"web/gallery/hierarchy.py"}
    for name in sorted(reviewed ^ includes.keys()):
        failures.append(f"{name}: missing literalinclude or execution policy")
    if failures:
        raise SystemExit("\n".join(failures))
    return blocks, includes, excerpts


def run_cpu(case, blocks):
    import torch

    scope = {}

    def execute(key):
        path, line, code = blocks[key]
        print(f"RUN {path}:{line} [{key[1]}]", flush=True)
        # Only the reviewed guide sections in read_examples are executable.
        exec(compile(code, str(path), "exec"), scope)  # noqa: S102

    if case == "boxes":
        execute(BOXES)
        assert len(scope["boxes"]) == 10
        return

    try:
        if case == "cart":
            execute(CART)
            torch.testing.assert_close(
                scope["after"][0], torch.tensor(0.213), atol=0.015, rtol=0
            )
            return
        if case == "stairs":
            execute(STAIRS)
            pos, _ = scope["rigids"].get_root_pose()
            torch.testing.assert_close(
                pos, scope["cloner"].env_origins, atol=1e-6, rtol=0
            )
            return

        # The standalone example must run without a box from another guide.
        execute(DIRECT)
        origins = scope["cloner"].env_origins.clone()
        if origins.shape != (16, 3):
            raise AssertionError(f"expected 16 XYZ origins, got {origins.shape}")
        expected = origins + torch.tensor([0.0, 0.0, 0.8])
        start = origins + torch.tensor([0.0, 0.0, 1.8])
        torch.testing.assert_close(scope["before"], start, atol=1e-6, rtol=0)
        for name in ("root_pos", "after"):
            torch.testing.assert_close(scope[name], expected, atol=1e-6, rtol=0)
        measured = [scope[name][1, 2].item() for name in ("before", "root_pos", "after")]

        section = (
            (DOCS / MULTI)
            .read_text()
            .split("## Compare reset reads")[1]
            .split("## ")[0]
        )
        table = [
            [float(cell) for cell in row.split("|")[2:5]]
            for row in section.splitlines()
            if row.startswith("| ")
            and row.endswith(" |")
            and row.split("|")[2].strip().replace(".", "").isdigit()
        ]
        target, expected_z, recorded_z = torch.tensor(table).T
        torch.testing.assert_close(target, torch.full((3,), 0.8))
        torch.testing.assert_close(expected_z, torch.tensor(measured))
        torch.testing.assert_close(recorded_z, torch.tensor(measured))

        # Exercise the visual box description and the selected reset in a fresh world.
        scope.clear()
        execute(PREPARE)
        ke = scope["ke"]
        world = scope["world"] = ke.sim.KangSimWorld(num_envs=16, add_ground=True)
        boxes = ke.sim.GridCloner(world, spacing=3.0).add_rigid(
            scope["box_asset"], obj_id=0, initial_root_pos=(0.0, 0.0, 1.8)
        )
        positions, rotations = (value.clone() for value in boxes.get_root_pose())
        execute(SELECTED)
        positions[1] = torch.tensor([0.0, 0.0, 0.8])
        rotations[1] = torch.tensor([0.0, 0.0, 0.38268343, 0.92387953])
        pos, quat = boxes.get_root_pose()
        torch.testing.assert_close(pos, positions, atol=1e-6, rtol=0)
        torch.testing.assert_close(quat, rotations, atol=1e-6, rtol=0)
    finally:
        if "world" in scope and case != "cart":
            scope["world"].release()


def run_viewer(name):
    import kangengine as ke

    # Exercise the original CLI and callbacks with a bounded headless frame.
    initialize = ke.App.initialize
    frames = 0

    def headless(app, width, height, hide_ui, up_axis, **kwargs):
        # Viewers with timeline widgets still need an active ImGui frame.
        initialize(
            app,
            640,
            480,
            hide_ui,
            up_axis,
            headless=True,
            graphics_backend_type=ke.render.BackendType.WEBGPU,
            **kwargs,
        )

    def frame(app):
        nonlocal frames
        try:
            app.setup()
            app.fixed_update(1 / 60)
            app.draw_frame()
            pixels = app.read_rgb_pixels()
            if pixels.shape != (480, 640, 3) or pixels.max() == pixels.min():
                raise AssertionError(
                    f"{name}: expected a nonuniform 640 x 480 RGB frame"
                )
            frames += 1
        finally:
            app.cleanup()
            app.close()

    args = GRAPHICS.get(name, [])
    if name == "view_bvh_character.py":
        # The child process runs in a new temporary directory.
        sample = runpy.run_path(
            str(ROOT / "python/examples/animation/retarget_roundtrip.py")
        )
        path = Path("second.bvh")
        ke.exports.save_motion_bvh(path=path, motion=sample["sample_clip"](0.12))
        args = [str(path)]
    script = str(ROOT / "python/examples" / name)
    with (
        patch.object(ke.App, "initialize", headless),
        patch.object(ke.App, "start", frame),
        patch.object(sys, "argv", [script, *args]),
    ):
        runpy.run_path(script, run_name="__main__")
    if frames != 1:
        raise AssertionError(f"{name}: expected one rendered frame, got {frames}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-only", action="store_true")
    parser.add_argument("--graphics", action="store_true")
    parser.add_argument("--include", choices=OPTIONAL, action="append", default=[])
    parser.add_argument(
        "--case",
        choices=[
            "reset",
            "stairs",
            "cart",
            "boxes",
            *GRAPHICS,
            "view_motion_party.py",
        ],
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()
    if args.case:
        if args.case in ("reset", "stairs", "cart", "boxes"):
            blocks, _, _ = read_examples(DOCS)
            run_cpu(args.case, blocks)
        else:
            run_viewer(args.case)
        return

    blocks, includes, excerpts = read_examples(DOCS)
    print(
        f"PASS sources | {len(blocks)} CPU blocks | {len(includes)} literalincludes | "
        f"{excerpts} other Python excerpts (not executed)",
        flush=True,
    )
    if args.source_only:
        return
    cases = ["reset", "stairs", "cart", "boxes"]
    skipped = {}
    if args.graphics:
        cases.extend(GRAPHICS)
    else:
        skipped.update(
            dict.fromkeys(GRAPHICS, "requires --graphics and headless WebGPU")
        )
        print(
            "SKIP viewer frames (requires --graphics and headless WebGPU)", flush=True
        )
    cases.extend(args.include)
    for name, reason in OPTIONAL.items():
        if name not in cases:
            skipped[name] = f"requires {reason}"
            print(f"SKIP {name} (requires {reason})", flush=True)
    for case in cases:
        print(
            f"RUN {case} {includes.get(case, 'CPU PhysX')} (timeout {TIMEOUT}s)",
            flush=True,
        )
        if case == NEWTON:
            command = [
                str(ROOT / "python/examples" / case),
                "--headless",
                "--device",
                "cpu",
                "--frames",
                "1",
            ]
        elif case == CUDA:
            command = [
                str(ROOT / "python/examples" / case),
                "--steps",
                "2",
                "--report-every",
                "1",
            ]
        else:
            command = [str(Path(__file__).resolve()), "--case", case]
        with tempfile.TemporaryDirectory() as cwd:
            subprocess.run(
                [sys.executable, *command],
                cwd=ROOT if case == "cart" else cwd,
                env=dict(os.environ, PYTHONPATH=str(ROOT / "python")),
                timeout=TIMEOUT,
                check=True,
            )
        print(f"PASS {case}", flush=True)

    report = DOCS / "sphinx/_build/examples-report.json"
    report.parent.mkdir(exist_ok=True)
    results = {
        "platform": f"{sys.platform} {platform.machine()}",
        "passed": cases,
        "skipped": skipped,
        "excerpts": excerpts,
        "timeout_seconds": TIMEOUT,
        "sections": [
            f"{page}:{line} {title}" for (page, title), (_, line, _) in blocks.items()
        ],
    }
    report.write_text(json.dumps(results, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
