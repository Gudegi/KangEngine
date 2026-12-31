"""Build the editable scenes and motion libraries from the examples shown alongside them."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import shutil
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import kangengine as ke
import numpy as np


EXAMPLES = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXAMPLES), str(EXAMPLES / "animation")]
import mjcf_dof_control  # noqa: E402
import sim_world_minimal as drop  # noqa: E402
import sim_world_multi_env as multi  # noqa: E402
import motion_matching_g1  # noqa: E402
import motion_matching_common as trajectory  # noqa: E402
import render_prim_scene  # noqa: E402
import view_pbr  # noqa: E402
import view_pbr_studio  # noqa: E402
import view_motion  # noqa: E402
import motion_matching_gallery as matching  # noqa: E402


def write_matching(path, database, clips):
    """Write G1 coordinates and normalized walking features for live WASM search."""
    with path.open("wb") as file:
        file.write(struct.pack("<4sII", b"KMM1", len(clips), database.num_frames))
        for array in (database.mean, database.scale, database.weights):
            file.write(array.astype("<f4").tobytes())
        for i, clip in enumerate(clips):
            name = clip.motion_name().encode()
            count = np.count_nonzero(database.motion_indices == i)
            file.write(
                struct.pack("<IIfI", clip.num_frames(), count, clip.fps(), len(name))
            )
            file.write(name + bytes(-len(name) % 4))
            file.write(clip.q.astype("<f4").tobytes())
            track = np.column_stack(
                (database.reference_positions(i), database.reference_quats_wxyz(i))
            )
            file.write(track.astype("<f4").tobytes())
        file.write(database.features.astype("<f4").tobytes())


def write_walk(path, app):
    roots, rotations = app.root_pos, app.local_rot
    with path.open("wb") as file:
        file.write(b"KWA2")
        file.write(struct.pack("<IIf", len(roots), rotations.shape[1], app.fps))
        file.write(roots.astype("<f4").tobytes())
        file.write(rotations.astype("<f4").tobytes())


@contextmanager
def setup(app, axis=ke.UpAxis.Z):
    try:
        app.initialize(width=800, height=450, headless=True, hide_ui=True, up_axis=axis)
        app.setup()
        yield app
    finally:
        app.close()


def camera(app):
    view = app.get_camera()
    return dict(
        eye=np.asarray(view.get_camera_pos()).tolist(),
        target=np.asarray(view.get_target_pos()).tolist(),
    )


def timing(app):
    substeps = app.timing.decimation
    if not substeps.is_integer():
        raise ValueError("Gallery physics requires whole substeps per fixed update")
    return dict(**camera(app), hz=app.timing.physics_hz, substeps=int(substeps))


def rigid_state(body, xml):
    data = ke.asset.RigidDesc.from_articulation(ke.asset.MJCFLoader.load(str(xml)))
    return dict(
        size=list(data.collision_geoms[0].size),
        positions=body.get_root_pos().reshape(-1, 3).tolist(),
        rotations=body.get_root_quat_xyzw().reshape(-1, 4).tolist(),
        velocities=body.get_root_vel().reshape(-1, 3).tolist(),
        angular=body.get_root_ang_vel().reshape(-1, 3).tolist(),
    )


def export_hierarchy(output, settings):
    with setup(render_prim_scene.MyApp(), ke.UpAxis.Y) as app:
        parent = app.scene.get_prim_at_path("/box")
        settings["hierarchy"] = dict(
            **camera(app),
            x=parent.get_local_translation().x,
            axesOrigin=app.axes_origin.tolist(),
            axesLength=app.axes_length,
            axesWidth=app.axes_width,
            childLength=app.child_axes_length,
        )
        # Draw the axes from the live child transform after slider edits.
        app.scene.remove_prim("/debug/box2_axes")
        app.save_scene(output / "hierarchy.kscene")


def export_materials(output, settings):
    with setup(view_pbr.PBRViewer()) as app:
        settings["materials"] = dict(
            **camera(app),
            toneMap=int(app.tone_map),
            exposure=app.exposure,
            bloom=app.bloom,
            lights=app.local_lights_enabled,
            lightPaths=[p.get_path() for p in app.local_light_prims],
        )
        app.save_scene(output / "materials.kscene")


def export_lighting(output, settings):
    with setup(view_pbr_studio.PBRStudioViewer()) as app:
        settings["lighting"] = dict(
            **camera(app),
            aces=app.use_aces,
            exposure=app.exposure,
        )
        app.save_scene(output / "lighting.kscene")


def export_drop(_output, settings):
    with setup(drop.MinimalSimWorldApp()) as app:
        settings["drop"] = dict(
            **timing(app),
            **rigid_state(app.ball, drop.BALL_XML),
            ground=drop.GROUND_SIZE,
            color=drop.BALL_COLOR,
            density=drop.BALL_DENSITY,
        )


def export_multi(_output, settings):
    args = multi.parse_args([])
    with setup(
        multi.MultiEnvSimWorldApp(args.num_envs, args.friction_switch_time)
    ) as app:
        settings["multi"] = dict(
            **timing(app),
            **rigid_state(app.box, app.box_xml),
            halfExtents=app.ramp_half_extents,
            position=app.ramp_pos,
            rotation=app.ramp_rot_xyzw,
            rampColor=app.ramp_color,
            colors=[multi.friction_group_color(i) for i in range(app.num_envs)],
            density=app.box_density,
            highGroup=app.high_friction_envs,
            low=app.low_friction_material.as_tuple(),
            high=app.high_friction_material.as_tuple(),
            switchTime=app.friction_switch_time,
        )


def export_robot(_output, settings):
    robot = mjcf_dof_control.MjcfDofControlApp(matching.DEFAULT_CHARACTER)
    robot.fixed_base = True
    with setup(robot) as app:
        settings["robot"] = dict(
            **timing(app),
            ground=app.ground_size,
            root=app.root_pos,
            rotation=app.root_rot_xyzw,
            color=app.visual_color,
            order=app.order,
            kp=app.kp,
            kd=app.kd,
            speed=app.anim_speed,
            animate=app.animate,
            names=list(app.dof_names),
            targets=app.targets.tolist(),
            waves=[app.joint_wave(i) for i in range(app.num_dofs)],
            limits=[app.slider_limits(i) for i in range(app.num_dofs)],
        )


def export_character(output, settings):
    with setup(
        view_motion.MotionViewer(
            view_motion.default_char_file(), view_motion.default_motion_file()
        )
    ) as app:
        shutil.copy2(app.char_file, output / "kw.xml")
        write_walk(output / "character.kwalk", app)
        settings["character"] = dict(
            **camera(app),
            ground=app.ground_size,
            speed=app.playback_speed,
            frames=len(app.root_pos),
            fps=app.fps,
        )


def export_matching(output, settings):
    mapper, clips = matching.make_clips()
    database = matching.database(mapper, clips)
    write_matching(output / "matching.kmm", database, clips)
    with setup(matching.Viewer(database, argparse.Namespace())) as app:
        controller = app.controller
        config = database.config
        settings["matching"] = dict(
            **camera(app),
            ground=app.ground_size,
            clips=len(clips),
            candidates=database.num_frames,
            walk=app.walk_speed,
            run=app.run_speed,
            follow=app.follow_camera,
            transition=controller.transition_half_life,
            spring=app.trajectory_half_life,
            interval=controller.search_interval,
            bias=controller.continuation_bias,
            positions=config.position_joints,
            velocities=config.velocity_joints,
            horizons=config.trajectory_times,
            radius=trajectory.ARROW_RADIUS,
            width=trajectory.TRAJECTORY_WIDTH,
            lookHeight=trajectory.LOOK_HEIGHT,
            pathHeight=trajectory.TRAJECTORY_HEIGHT,
            lookLength=trajectory.LOOK_LENGTH,
            pathLength=trajectory.TRAJECTORY_ARROW_LENGTH,
            lookColor=list(ke.preset_rgba(trajectory.LOOK_COLOR)),
            pathColor=list(ke.preset_rgba(trajectory.TRAJECTORY_COLOR)),
            showLook=app.show_look,
            showPath=app.show_trajectory,
        )


def copy_g1(output):
    robot = matching.DEFAULT_CHARACTER.parent
    model = robot / "g1_29dof.xml"
    (output / "g1/meshes").mkdir(parents=True, exist_ok=True)
    shutil.copy2(model, output / "g1")
    shutil.copy2(robot / "LICENSE.txt", output / "g1")
    for mesh in ET.parse(model).findall("asset/mesh"):
        shutil.copy2(robot / "meshes" / mesh.attrib["file"], output / "g1/meshes")


def export(output, only=None):
    output.mkdir(parents=True, exist_ok=True)
    catalog = output / "gallery.json"
    settings = json.loads(catalog.read_text()) if only else {}

    # Never stamp an untouched scene with the hash of a newer Python file.
    exporters = {
        "hierarchy": (export_hierarchy, render_prim_scene),
        "materials": (export_materials, view_pbr),
        "lighting": (export_lighting, view_pbr_studio),
        "drop": (export_drop, drop),
        "multi": (export_multi, multi),
        "robot": (export_robot, mjcf_dof_control),
        "character": (export_character, view_motion),
        "matching": (export_matching, motion_matching_g1, trajectory, matching),
    }
    selected = only or exporters.keys()
    if {"robot", "matching"}.intersection(selected):
        copy_g1(output)

    sources = settings.setdefault("sources", {})
    for name in selected:
        generate, *modules = exporters[name]
        for module in modules:
            path = Path(module.__file__)
            sources[path.relative_to(EXAMPLES).as_posix()] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
        generate(output, settings)

    catalog.write_text(json.dumps(settings, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("build/web/gallery"))
    parser.add_argument(
        "--only", nargs="+", help="Refresh selected entries in an existing gallery"
    )
    args = parser.parse_args()
    export(args.output, args.only)
