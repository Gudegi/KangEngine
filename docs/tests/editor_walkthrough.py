"""Check starter projects and capture editor frames with an optional local Mixamo clip."""

import subprocess
import sys
import time
from pathlib import Path

import imageio.v3 as iio
import kangengine as ke
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python/examples/smoke/rendering/webgpu"))
from editor_shapes_smoke import create, open_shape  # noqa: E402
from editor_workspace_smoke import (  # noqa: E402
    capture,
    choose_preview,
    click,
    click_button,
    default_fbx_file,
    draw_frames,
    finish_load,
    finish_project,
    isolated_preferences,
    pointer,
    press,
    run_session,
    timeline_rect,
)
from kangengine_editor.workspaces import simulation  # noqa: E402
from motion_timeline_smoke import drag, saved_motion  # noqa: E402

OUT = ROOT / "docs/images/editor"
MIXAMO_PAIR = ROOT / "assets/retarget/angle/pairs/mixamo_to_kw5_angle_retarget.json"


def shot(app, name, *, publish=True):
    draw_frames(app, 4)
    pixels = capture(app)
    assert pixels.std() > 5
    if publish and "--capture" in sys.argv:
        OUT.mkdir(exist_ok=True)
        iio.imwrite(OUT / f"{name}.png", pixels)
    print(name, pixels.shape, flush=True)


def welcome(app):
    app._welcome = True
    shot(app, "welcome")
    click(app, 585, 421)
    shot(app, "ball")
    ball = app.scene.get_prim_at_path("/Ball")
    np.testing.assert_allclose(ball.get_world_translation().z, 2.6, atol=1e-5)
    click(app, 600, 170)
    press(app, ke.keys.ENTER)
    deadline = time.monotonic() + 8
    while ball.get_world_translation().z > 1.55 and time.monotonic() < deadline:
        app.update_and_draw()
    assert app._physics_preview_active and ball.get_world_translation().z < 1.55
    shot(app, "playing")
    click(app, 568, 16)
    draw_frames(app, 3)
    assert not app._physics_preview_active
    np.testing.assert_allclose(ball.get_world_translation().z, 2.6, atol=1e-5)


def stairs(app):
    draw_frames(app, 5)
    for kind in ("Floor", "Stairs", "Sphere"):
        open_shape(app, kind)
        create(app)
    sphere = app.scene.get_prim_at_path("/Sphere")
    sphere.set_local_translation(ke.Vec3(0.64, 0, 2))
    app.set_camera_view(position=[3, -4, 2.6], target=[0, 0, 1])
    app.select_prim(sphere)
    shot(app, "stairs")
    click(app, 848, 25)
    deadline = time.monotonic() + 6
    while time.monotonic() < deadline:
        app.update_and_draw()
        if abs(sphere.get_world_translation().z - 0.95) < 0.001:
            break
    shot(app, "landed")
    np.testing.assert_allclose(sphere.get_world_translation().z, 0.95, atol=0.002)
    click(app, 968, 25)
    draw_frames(app, 3)
    np.testing.assert_allclose(sphere.get_world_translation().z, 2.0)
    click(app, 30, 30)
    shot(app, "menu")


def check_kw(motion, surface, display):
    assert motion.motion_name() == "KW Walking"
    assert motion.num_frames() == 211 and motion.fps() == 30
    assert motion.num_joints() == 13
    assert display == "Mesh" and isinstance(surface, ke.visual.ArticulatedSurface)
    source = np.load(
        ROOT / "assets/characters/kw/motions/Walking.npy", allow_pickle=True
    ).item()
    np.testing.assert_allclose(
        motion.root_translations(), source["rootTranslations"], atol=1e-6
    )
    np.testing.assert_allclose(
        motion.local_rotations_wxyz(), source["localRotations"], atol=1e-6
    )


def walk(app, project):
    app._welcome = True
    draw_frames(app, 4)
    click(app, 1050, 476)
    draw_frames(app, 4)
    edit = app.tools["Edit"]
    check_kw(edit.source, edit.surface, edit.display)
    edit_keys(app, project)


def edit_fbx(app, project):
    finish_load(app)
    app.sequencer.set_current_frame(24)
    draw_frames(app, 5)
    click_button(app, "Edit Motion", colored=True)
    draw_frames(app, 5)
    assert app.tools["Edit"].document.skin is not None
    click_button(app, "Mesh##display", colored=True)
    app.set_camera_view(position=[-1.7, -2.65, 1.15], target=[-0.5, 0, 0.75])
    edit_keys(app, project)


def edit_keys(app, project):
    edit = app.tools["Edit"]
    doc = edit.document
    skinned = doc.skin is not None
    edit._seek(24)
    draw_frames(app, 4)
    click_button(app, "Key pose", colored=True)
    assert {key.frame for key in doc.edits.keys} == {24}
    pointer(app, 650, 160, 0)
    shot(app, "mixamo-edit" if skinned else "key24")
    # The right dock differs between Edit a Walk and an imported character.
    left, top, span, _ = timeline_rect(app)
    legend = edit.timeline.panel.legend_width()
    width = (span - legend - 8) / (edit.last_frame + 1)
    x = round(left + legend + 24.5 * width)

    def move():
        drag(app, x, top + 114, round(5 * width))
        assert {key.frame for key in doc.edits.keys} == {29}

    move()
    pointer(app, 650, 160, 0)
    shot(app, "key29", publish=not skinned)
    click_button(app, "Undo", colored=True)
    assert {key.frame for key in doc.edits.keys} == {24}
    move()
    app.save_project(project)
    finish_project(app)
    assert saved_motion(project).edits == doc.edits
    app.open_project(project)
    finish_project(app)
    assert {key.frame for key in app.tools["Edit"].document.edits.keys} == {29}
    draw_frames(app, 4)
    click_button(app, "Resume Editing", colored=True)
    draw_frames(app, 5)
    edit = app.tools["Edit"]
    edit._seek(29)
    if skinned:
        assert edit.document.skin == doc.skin
        click_button(app, "Mesh##display", colored=True)
    else:
        check_kw(edit.source, edit.surface, edit.display)
        shot(app, "reopened")
    click_button(app, "Curves##timeline", colored=True)
    edit._seek(40)
    click_button(app, "Root##source", colored=True)
    if not skinned:
        # Raise the Timeline divider so all three curves are readable.
        _, top, _, _ = timeline_rect(app)
        for delta, down in ((0, 0), (0, 1), (80, 1), (165, 1), (165, 0)):
            pointer(app, 850, top - 13 - delta, down)
        assert timeline_rect(app)[3] > 300
        pointer(app, 650, 160, 0)
    shot(app, "curves", publish=not skinned)
    value = edit.channels._current_value(edit)
    np.testing.assert_allclose(value, 0.2723 if skinned else 0.1480, atol=1e-4)
    target = 0.15 if skinned else 0.30
    edit.channels.put(edit, 40, target)
    shot(app, "adjusted", publish=not skinned)
    np.testing.assert_allclose(edit.channels._current_value(edit), target, atol=1e-4)
    click_button(app, "Undo", colored=True)
    np.testing.assert_allclose(edit.channels._current_value(edit), value, atol=1e-4)


def generated_clip(app, distance):
    finish_load(app)
    draw_frames(app, 4)
    assert app.active == "Viewer" and app.playback_controller.has_targets, app.status
    clip = app.selected_clip.motion
    assert clip.num_frames() == 12
    np.testing.assert_allclose(clip.fps(), 30, atol=1e-3)
    roots = clip.root_translations()
    np.testing.assert_allclose(roots[-1] - roots[0], [0, 0, distance], atol=1e-5)
    panel = app.sequencer
    panel.set_current_frame(0)
    panel.set_playing(True)
    deadline = time.monotonic() + 3
    while panel.current_frame() == 0:
        assert time.monotonic() < deadline, "Timeline did not advance"
        app.update_and_draw()
    panel.set_playing(False)
    panel.set_current_frame(11)
    draw_frames(app, 2)
    assert panel.current_frame() == 11
    print("Verified 12-frame playback and endpoint", roots[-1] - roots[0], flush=True)


def preview(app):
    finish_load(app)
    draw_frames(app, 5)
    imported = app.selected_clip is not None
    if not imported:
        click_button(app, "Preview walk", colored=True)
    assert app.active == "Viewer"
    app.sequencer.set_current_frame(35)
    draw_frames(app, 4)
    first = app.selected_clip
    if imported:
        assert first.display == "Mesh"
        app.set_camera_view(position=[2.85, -0.95, 1.2], target=[0.26, 0.9, 0.75])
    else:
        check_kw(first.motion, first.visual, first.display)
    shot(app, "preview" if imported else "kw-preview")
    first.document.ui("motion.set_contacts", enabled=True)
    first.document.ui("motion.preview_mirror", enabled=True)
    if imported:
        app._open_skeletal(background=True, imported=first.imported)
        finish_load(app)
        app.sequencer.set_current_frame(35)
        draw_frames(app, 4)
        # Face the two mirrored FBX poses from +X at equal depth.
        first.offset[0] = app.selected_clip.translation[0] - first.translation[0]
        app._reposition()
        x = float(app._clip_world_points(first)[0, 0])
        app.set_camera_view(position=[x + 3.65, 0, 1.25], target=[x, 0, 0.74])
    else:
        choose_preview(app, "Preview walk")
    assert len(app.clips) == 2 and first.contacts.enabled and first.mirror.enabled
    assert not app.selected_clip.mirror.enabled
    shot(app, "compare", publish=imported)


def retarget(app, directory):
    finish_load(app)
    angle = app.tools["Angle"]
    assert angle.config is not None, angle.status
    assert len(angle.config.joint_map) == 17
    source = angle.source_motion
    assert source.num_frames() == 104 and source.fps() == 30
    shot(app, "mixamo-mapping")
    click_button(app, "Preview full motion", colored=True)
    draw_frames(app, 5)
    assert angle.review, angle.status
    result = angle.result_motion
    assert result.num_frames() == source.num_frames() and result.fps() == source.fps()
    assert set(result.node_names()) == set(angle.config.joint_map.values())

    angle.sequencer.set_current_frame(35)
    draw_frames(app, 4)
    assert (
        angle.source_preview._displayed_state[0]
        == angle.target_preview._displayed_state[0]
        == 35
    )
    app.set_camera_view(position=[0.8, 1.13, 3.8], target=[0.8, 0.68, 0.4])
    shot(app, "mixamo-kw5")

    path = directory / "KW5.bvh"
    angle.motion_path_text = str(path)
    angle._save_motion()
    assert angle.saved_motion == path, angle.status
    saved = ke.asset.BVHLoader.load_motion(
        bvh_path=str(path), scale=1.0, has_armature_joint=False
    )
    assert saved.num_frames() == result.num_frames()
    assert saved.node_names() == result.node_names()
    np.testing.assert_allclose(saved.fps(), result.fps(), atol=1e-4)
    np.testing.assert_allclose(
        saved.global_positions(), result.global_positions(), atol=1e-5
    )
    print("Verified Mixamo -> KW5 and BVH export across 104 frames", flush=True)


def mixamo(directory):
    source = default_fbx_file()
    if not source.is_file():
        print("SKIP Mixamo -> KW5 (requires a local assets/external/Capoeira.fbx)")
        return
    args = ["--motion", str(source)]
    run_session(args, preview, width=1600, height=960)
    run_session(args, edit_fbx, directory / "Capoeira.kproj", width=1920, height=1080)
    run_session(
        ["--retarget", "angle", *args, "--config", str(MIXAMO_PAIR)],
        retarget,
        directory,
        width=1600,
        height=960,
    )


def output(app, directory):
    simulation.start_sample(app)
    app._panel_layout.select_workspace("Rendering")
    shot(app, "output")
    app.set_video_recording_dir(directory)
    click_button(app, "Save PNG", colored=True)
    draw_frames(app, 6)
    (image_path,) = directory.glob("*.png")
    rendered = iio.imread(image_path)
    assert rendered.shape[:2] == (1080, 1920) and rendered.std() > 5
    if "--capture" in sys.argv:
        (OUT / "render.png").write_bytes(image_path.read_bytes())


if __name__ == "__main__":
    with isolated_preferences() as directory:
        run_session([], welcome)
        run_session(["--workspace", "Layout"], stairs, width=1280)
        run_session([], walk, directory / "KW.kproj", width=1920, height=1080)

    # The curves exercise raises the divider. Show the default viewer layout.
    with isolated_preferences() as directory:
        run_session(["--workspace", "Animation"], preview, width=1440, height=960)
        run_session(
            ["--workspace", "Rendering"], output, directory, width=1440, height=960
        )

    with isolated_preferences() as directory:
        mixamo(directory)

    with isolated_preferences() as directory:
        clips = directory / "motion-demo"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "python/examples/animation/retarget_roundtrip.py"),
                str(clips),
            ],
            check=True,
            timeout=60,
        )
        for filename, distance in (
            ("second.bvh", 0.12),
            ("second_retargeted.bvh", 0.08956),
        ):
            run_session(
                [
                    "--workspace",
                    "Animation",
                    "--motion",
                    str(clips / filename),
                    "--motion-scale",
                    "1",
                    "--studio",
                ],
                generated_clip,
                distance,
            )
