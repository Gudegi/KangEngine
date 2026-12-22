"""Exercise workspace layouts and motion tools with windowless ImGui input."""

from pathlib import Path
import sys
from unittest.mock import patch

import kangengine as ke
from kangengine.app.mcp.control import camera_get
import numpy as np
from remote_ui_smoke import (
    click, click_button, isolated_preferences, pointer, preferences_path, press, widget_position,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from kangengine_editor.editor import Editor, parse_args
from kangengine_editor.workspaces import registry
from simulation.scene_editor_ball_drop import BallDrop
from view_fbx_character import default_fbx_file


def switch(app, name):
    click(app, 40 if name == "Layout" else 120, 32)
    for _ in range(3):
        app.update_and_draw()
    assert app._panel_layout.workspace == name


def open_from_view(app, name, menu_y):
    click(app, 165, 10)
    click(app, 195, menu_y)
    assert app._panel_layout.is_panel_open(name)


def drag(app, x, y, dx, dy):
    pointer(app, x, y, 0)
    pointer(app, x, y, 1)
    pointer(app, x + dx // 2, y + dy // 2, 1)
    pointer(app, x + dx, y + dy, 1)
    pointer(app, x + dx, y + dy, 0)


def open_and_move(app, name, menu_y):
    open_from_view(app, name, menu_y)
    # Move the floating panel by its title bar. Its close button moves with it.
    drag(app, 170, 70, 100, 80)


def check_motion_tools(app, motion):
    controller = app.playback_controller
    viewer = app.sequencer
    viewer.set_playing(False)
    viewer.set_current_time(35.75 / viewer._frame_spec()[1])
    assert viewer.current_frame() == 35
    app._panel_layout.set_panel_open("Timeline", False)
    click_button(app, "Edit Motion", colored=True)
    edit = app.tools["Edit"]
    assert app.active == "Edit" and edit.frame == 35
    assert app._scene_open_warning()
    assert app._panel_layout.is_panel_open("Timeline")
    assert edit.source.num_frames() == 90
    np.testing.assert_allclose(
        edit.source.global_positions()[0, 1], [0, 1, 0], atol=1e-6
    )
    edit._seek(20)
    click_button(app, "Back to Viewer", colored=True)
    assert app.active == "Viewer" and viewer.current_frame() == 35
    assert app._scene_open_warning()
    assert controller.get_targets() == [viewer]
    app._panel_layout.set_panel_open("Timeline", False)
    click_button(app, "Resume Editing", colored=True)
    assert app._panel_layout.is_panel_open("Timeline")
    assert app.active == "Edit" and app.tools["Edit"] is edit and edit.frame == 20
    click_button(app, "Close Project...")
    assert app._confirm_close and app.active == "Edit"
    click_button(app, "Cancel")
    assert not app._confirm_close and app.tools["Edit"] is edit
    click_button(app, "Close Project...")
    click_button(app, "Discard", colored=True)
    assert app.active == "Viewer" and "Edit" not in app.tools
    assert not app._scene_open_warning()
    # The last sample belongs to the clip until the entire interval has elapsed.
    viewer.set_current_time(89.75 / viewer._frame_spec()[1])
    click_button(app, "Edit Motion", colored=True)
    edit = app.tools["Edit"]
    assert edit.frame == 89 and edit.range_start <= 89 <= edit.range_end
    click_button(app, "Add target")
    assert edit.edits.target(89, edit.joint_idx) is not None, edit.status
    app.close_motion()
    edit = app.open_motion()
    for _ in range(3):
        app.update_and_draw()
    app._panel_layout.set_panel_open("Timeline", False)
    click(app, 350, 550)  # Focus the viewport below the interaction tools.
    local = np.asarray(edit.handle.get_local_translation())
    edit.handle.set_local_translation(ke.Vec3(*(local + [0.02, 0, 0])))
    app.update_and_draw()
    assert edit.pending is not None
    with patch.object(Editor, "keyboard_input_captured", True):
        press(app, ke.keys.ENTER)
        press(app, ke.keys.BACKSPACE)
        assert edit.pending is not None and not edit.edits.targets
    press(app, ke.keys.BACKSPACE)
    assert edit.pending is None and not edit.edits.targets
    edit.handle.set_local_translation(ke.Vec3(*(local + [0.02, 0, 0])))
    app.update_and_draw()
    assert edit.pending is not None
    press(app, ke.keys.ENTER)
    assert edit.pending is None and edit.edits.targets
    saved = edit.edits

    app._panel_layout.select_workspace("Retarget")
    app.update_and_draw()
    assert controller.get_targets() == [edit.timeline]
    angle = app.open_retarget("Angle", source_path=motion, target_path=motion)
    angle._auto_map_names()
    angle._compute_retarget(5)
    assert angle.showing_result, angle.status
    source = angle.retarget_source_motion
    expected = ke.animation.AngleRetargeter(
        source.skeleton_tree, angle.target_edit.tree, angle.config
    ).retarget_motion(source)
    np.testing.assert_allclose(
        angle.result_motion.global_matrices(), expected.global_matrices()
    )
    ik = app.open_retarget("IK", source_path=motion)
    app.update_and_draw()
    assert controller.get_targets() == [ik.sequencer], ik.status
    app.activate("Angle")
    assert controller.get_targets() == [angle.sequencer] and angle.showing_result
    app.activate("Edit")
    assert controller.get_targets() == [edit.timeline] and edit.edits == saved
    app.activate("Viewer")
    assert controller.get_targets() == [viewer] and not viewer.is_playing()
    app._panel_layout.select_workspace("Animation")


def check_welcome(app):
    app._welcome = app.args.welcome
    for _ in range(4):
        app.update_and_draw()
    press(app, ke.keys.ESCAPE)
    assert not app._welcome
    # In the empty editor Escape still opens the exit prompt and cancels it.
    click(app, 400, 400)
    assert not app.keyboard_input_captured
    press(app, ke.keys.ESCAPE)
    assert app.keyboard_input_captured
    press(app, ke.keys.ESCAPE)
    click(app, 400, 400)
    assert not app.keyboard_input_captured
    app._welcome = True
    for _ in range(4):
        app.update_and_draw()
    click(app, 580, 380)  # Edit a Walk at 1000 x 850
    for _ in range(4):
        app.update_and_draw()
    assert not app._welcome and app.active == "Edit"
    assert app.get_selection().prim == app.tools["Edit"].handle.prim
    assert app._panel_layout.workspace == "Animation"
    for name in ("Scene", "Performance", "Inspector", "Renderer Debug"):
        assert app._panel_layout.is_panel_open(name)
    switch(app, "Layout")
    assert not app._panel_layout.is_panel_open("Timeline")


def check_studio(app):
    for _ in range(3):
        app.update_and_draw()
    assert app.up_axis == ke.UpAxis.Y and app._panel_layout.workspace == "Animation"
    stage = f"{app._motion_preview_root()}/Studio"
    for name in ("Floor", "Fill", "Rim"):
        assert app.scene.get_prim_at_path(f"{stage}/{name}") is not None
    assert app.sequencer is not None


def check_workspaces(app, directory):
    layout = app._panel_layout
    BallDrop.create_scene(app)
    ball = app.scene.get_prim_at_path("/Ball")
    ball.set_local_translation(ke.Vec3(0.4, 0, 3))
    camera = camera_get(app)
    for _ in range(5):
        app.update_and_draw()
    assert layout.workspace == "Layout" and app.sequencer is None
    open_and_move(app, "Timeline", 187)
    switch(app, "Animation")
    assert layout.is_panel_open("Timeline") and layout.is_panel_open("Motion Tools")
    assert camera_get(app) == camera and app.get_selection().prim == ball
    assert ball.get_world_translation().z == 3
    open_and_move(app, "Physics Inspector", 205)
    switch(app, "Layout")
    assert not layout.is_panel_open("Physics Inspector")
    click(app, 628, 150)
    assert not layout.is_panel_open("Timeline")
    switch(app, "Animation")
    assert layout.is_panel_open("Timeline")
    click(app, 628, 150)
    assert not layout.is_panel_open("Physics Inspector")

    # Claim the preferred preview name before loading the first clip.
    app.scene.define_prim("/MotionPreview", ke.scene.PrimType.XFORM)
    app.scene.define_prim("/MotionPreview_1", ke.scene.PrimType.XFORM)
    motion = directory / "test.bvh"
    motion.write_text(
        "HIERARCHY\nROOT Hips\n{\n OFFSET 0 0 0\n"
        " CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n"
        " JOINT Chest\n {\n  OFFSET 0 1 0\n  CHANNELS 3 Zrotation Xrotation Yrotation\n"
        "  End Site\n  {\n   OFFSET 0 1 0\n  }\n }\n}\n"
        "MOTION\nFrames: 90\nFrame Time: 0.0333333333\n" + "0 0 0 0 0 0 0 0 0\n" * 90
    )
    app.skeletal_path = str(motion)
    click_button(app, "Load character")
    assert app.playback_controller.has_targets, app.status
    panel = app.sequencer
    panel.set_loop_range(10, 70)
    panel.set_current_frame(35)
    camera = camera_get(app)
    switch(app, "Layout")
    assert camera_get(app) == camera and app.get_selection().prim == ball
    assert app.timeline_frame() == panel.current_frame() == 35 and not panel.is_playing()
    click(app, 350, 550)  # Give the viewport keyboard focus.
    press(app, ke.keys.SPACE)
    assert panel.is_playing()
    switch(app, "Animation")
    assert panel.is_playing() and tuple(panel.loop_range()) == (10, 70)
    assert app.playback_controller.get_targets() == [panel]
    assert not app._physics_preview_active

    # The skeletal visual already removes its own subtree.
    preview = app._motion_preview_root()
    assert preview == "/MotionPreview_2"
    subjects = app.scene.get_prim_at_path(f"{preview}/Subjects")
    with patch.object(app.scene, "remove_prim", wraps=app.scene.remove_prim) as remove:
        app._remove("skeletal")
        remove.assert_not_called()
    assert not subjects.get_children()

    # Also cover a real skinned surface when the external sample is installed.
    if default_fbx_file().is_file():
        app.skeletal_path = str(default_fbx_file())
        app._replace("skeletal")
        clip = app.clips["skeletal"]
        pos = clip.parent.get_world_translation()
        np.testing.assert_allclose([pos.x, pos.y, pos.z], clip.translation)
        app._remove("skeletal")
        assert not subjects.get_children()
    app.skeletal_path = str(motion)
    app._replace("skeletal")
    check_motion_tools(app, motion)
    with patch.object(app, "_draw_motion_tools", side_effect=ValueError("Clip error")):
        app.update_and_draw()
    with patch.object(ke.imgui, "text_wrapped", wraps=ke.imgui.text_wrapped) as message:
        app.update_and_draw()
        message.assert_any_call("Clip error")
        layout.select_workspace("Retarget")
        message.reset_mock()
        app.update_and_draw()
        assert all(call.args != ("Clip error",) for call in message.call_args_list)
    layout.select_workspace("Animation")
    app.update_and_draw()
    path = directory / "edited.kscene"
    app.save_scene(path)
    app.load_scene(path)
    assert app.scene.get_prim_at_path("/MotionPreview") is not None
    assert app.scene.get_prim_at_path("/MotionPreview_1") is not None
    assert app.scene.get_prim_at_path(preview) is None
    assert not app.playback_controller.has_targets
    assert app.sequencer is None and not app.clips and not app.tools
    ball = app.scene.get_prim_at_path("/Ball")
    assert ball.get_world_translation().z == 3
    click(app, 485, 10)  # Step, then cross workspaces before Stop.
    switch(app, "Layout")
    assert app.timeline_frame() is None
    assert app._physics_preview_active and ball.get_world_translation().z < 3
    click(app, 541, 10)
    assert not app._physics_preview_active and ball.get_world_translation().z == 3

    # Replacing a source must leave exactly one live preview and timeline.
    layout.select_workspace("Retarget")
    ik = app.open_retarget("IK", source_path=motion)
    first = ik.source_visual.path
    ik._multiply_source_scale(2)
    ik._load_source_motion(motion)
    app.update_and_draw()
    assert app.scene.get_prim_at_path(first) is None
    assert app.scene.get_prim_at_path(ik.source_visual.path) is not None
    assert app.playback_controller.get_targets() == [ik.sequencer]
    ik._clear_all()
    assert not app.playback_controller.has_targets

    angle = app.open_retarget("Angle", source_path=motion, target_path=motion)
    assert angle.config is not None, angle.status
    angle.source_translation_unit_scale = 0.01
    angle.config_path_text = str(directory / "test_angle_retarget.json")
    angle._export_config()
    app.update_and_draw()
    assert not app._scene_open_warning(), angle.status
    angle.target_edit.multiply_root_scale(2)
    app.activate("Viewer")
    assert "Angle" in app._scene_open_warning()


def toggle_addon(app, name):
    x, y = widget_position(app, f"Enable on next start##{name}", "checkbox")
    click(app, x + 8, y + 7)


def open_addons(app):
    for _ in range(3):
        app.update_and_draw()
    click(app, 107, 10)  # Settings
    click(app, 132, 51)  # Add-ons
    assert app._panel_layout.is_panel_open("Add-ons")


def check_enable(app, directory):
    # Layout kept this panel open when we registered the folder, even though
    # the intervening session used only the new add-on's workspace.
    for _ in range(3):
        app.update_and_draw()
    assert app._panel_layout.is_panel_open("Add-ons")
    assert not app._editor_addons

    # Block the temporary file, then retry without restarting.
    blocker = preferences_path(directory).with_suffix(".yaml.tmp")
    blocker.mkdir(parents=True)
    toggle_addon(app, "training")
    assert app.registry.save_error and not app._editor_addons
    blocker.rmdir()
    toggle_addon(app, "training")
    assert not app.registry.save_error and app._editor_addons == ["training"]
    assert not app._panel_layout.has_panel("Training Monitor")


def check_folder(app, root):
    open_addons(app)
    with patch.object(Path, "home", return_value=root):
        click_button(app, "Add Folder", colored=True)
    assert app.registry.picking_folder
    click(app, 226, 602)  # Confirm the current folder in the directory dialog.
    assert app._editor_addon_folders == [str(root)] and not app._editor_addons
    toggle_addon(app, root.name)
    assert app._editor_addons and "Local" not in app.registry.workspaces


def check_unregister(app, root):
    open_addons(app)
    assert app._panel_layout.workspace == "Local"
    click_button(app, f"Remove##{root}")
    assert not app._editor_addon_folders and not app._editor_addons
    assert app._panel_layout.workspace == "Local" and (root / "addon.py").is_file()


def check_tool_failures(app):
    background = app.open_tool("Background")
    foreground = app.open_tool("Foreground")
    foreground.sequencer.set_motion("Preview", 10, 30)
    with patch.object(background, "poll", side_effect=ValueError("job failed")) as poll:
        with patch.object(foreground, "pre_render") as render:
            app.update_and_draw()
            app.update_and_draw()
            poll.assert_called_once()
            assert render.call_count == 2 and app.active == "Foreground"
            assert "Background" not in app._scene_open_warning()

    click_button(app, "Retry Background")
    with patch.object(background, "poll") as poll:
        app.update_and_draw()
        poll.assert_called_once()
    assert app.tools["Background"] is background

    app.playback_controller.set_playing(True)
    with patch.object(foreground, "pre_render", side_effect=SystemExit("render failed")):
        app.update_and_draw()
        assert not app.playback_controller.playing
    with patch.object(foreground, "has_unsaved_edits", side_effect=RuntimeError("dirty check failed")):
        assert "Foreground" in app._scene_open_warning()
    assert app.open_tool("Background") is background
    assert app.playback_controller.get_targets() == [background.sequencer]


def check_addon(app, directory, events):
    app.events = events
    layout = app._panel_layout
    edit = app.tools["Edit"]
    edit._seek(17)
    edit.timeline.panel.set_loop_range(10, 70)
    for _ in range(3):
        app.update_and_draw()
    assert layout.workspace == "Training" and app.monitor_frame == 17
    assert layout.has_panel("Camera View") and not layout.is_panel_open("Camera View")
    assert not layout.has_panel("Partial")
    assert "zbad" in app.registry.errors
    calls = app.monitor_calls
    for name in ("Layout", "Animation", "Retarget", "Simulation", "Rendering", "Training"):
        layout.select_workspace(name)
        app.update_and_draw()
        assert layout.workspace == name
        assert layout.is_panel_open("Training Monitor") == (name == "Training")
        if name != "Training":
            assert app.monitor_calls == calls
        assert app.playback_controller.get_targets() == [edit.timeline]
        assert app.timeline_frame() == 17 and tuple(edit.timeline.panel.loop_range()) == (10, 70)
    assert app.active == "Edit" and app.tools["Edit"] is edit
    assert app.monitor_calls == calls + 1

    # Cross the inclusive loop boundary with exactly one playback tick per draw.
    panel = edit.timeline.panel
    panel.set_loop(True)
    edit._seek(69)
    app.playback_controller.set_playing(True)
    with patch.object(app, "get_delta_time", return_value=1 / edit.source.fps()):
        for name, frame in (("Animation", 70), ("Training", 10), ("Layout", 11)):
            layout.select_workspace(name)
            app.update_and_draw()
            assert layout.workspace == name and app.playback_controller.playing
            assert app.timeline_frame() == edit.frame == frame
            assert tuple(panel.loop_range()) == (10, 70)
            if name == "Training":
                assert app.monitor_frame == frame

    edit._seek(17)
    open_from_view(app, "Training Monitor", 331)
    assert layout.workspace == "Layout" and not app.playback_controller.playing
    assert app.monitor_frame == app.timeline_frame() == 17
    assert app.playback_controller.get_targets() == [edit.timeline]
    layout.set_panel_open("Training Monitor", False)
    layout.select_workspace("Training")
    app.update_and_draw()

    calls = app.monitor_calls
    layout.set_panel_open("Failure", True)
    for _ in range(3):
        app.update_and_draw()
    assert app.fail_calls == 1 and app.registry.panel_errors == {"Failure": "draw failed"}
    assert app.monitor_calls > calls
    click_button(app, "Retry")
    assert app.fail_calls == 2
    layout.set_panel_open("Failure", False)
    layout.set_panel_open("Add-ons", True)
    app.update_and_draw()
    app.start_video_recording(directory / "toggle.mp4")
    toggle_addon(app, "training")
    assert app.is_video_recording()
    app.stop_video_recording()
    assert not app._editor_addons and layout.workspace == "Training"
    assert app.tools["Edit"] is edit and app.monitor_frame == 17
    assert app.playback_controller.get_targets() == [edit.timeline] and not events

    check_tool_failures(app)
    with patch.object(app.tools["Background"], "close", side_effect=RuntimeError("close failed")):
        with patch.object(app.tools["Foreground"], "close") as close:
            app.load_scene(directory / "edited.kscene")
            close.assert_called_once()
    assert events == ["scene"] and not app.registry.panel_errors
    assert app.scene.get_prim_at_path("/MotionPreview") is not None
    assert app.get_selection().prim is None and not app.tools
    assert not app.playback_controller.has_targets
    layout.set_panel_open("Timeline", False)
    layout.select_workspace("Layout")
    layout.set_panel_open("Training Monitor", True)
    app.update_and_draw()


def check_reenabled(app):
    app.events = []
    layout = app._panel_layout
    app.update_and_draw()
    assert layout.workspace == "Training" and not layout.is_panel_open("Timeline")
    switch(app, "Layout")
    assert layout.is_panel_open("Training Monitor")


def check_overflow(app):
    layout = app._panel_layout
    assert not layout.has_panel("Training Monitor") and not app._editor_addons
    for _ in range(3):
        app.update_and_draw()
    click(app, 615, 32)  # More
    click(app, 510, 141)
    assert layout.workspace == "Experiment workspace 5"
    switch(app, "Layout")


def run_session(args, check, *params, width=1000):
    app = Editor(parse_args(args))
    try:
        app.initialize(
            width=width,
            height=850,
            up_axis=ke.UpAxis.Y if app.args.y_up else ke.UpAxis.Z,
            headless=True,
            graphics_backend_type=ke.render.BackendType.WEBGPU,
        )
        app.setup()
        check(app, *params)
    finally:
        app.close()


def timeline_rect(app):
    rects = []

    def measure():
        rects.append((*ke.imgui.cursor_screen_pos(), *ke.imgui.content_region_avail()))

    with patch.object(app, "_draw_timeline", measure):
        for _ in range(3):
            app.update_and_draw()
    return rects[-1]


def customize_layout(app, rects):
    for _ in range(3):
        app.update_and_draw()
    open_and_move(app, "Timeline", 187)
    before = timeline_rect(app)
    drag(app, 638, 439, 62, 51)
    app._panel_layout.set_panel_open("Inspector", False)
    rects["Layout"] = timeline_rect(app)
    assert rects["Layout"][2] > before[2]
    switch(app, "Animation")
    before = timeline_rect(app)
    # Resize both splits, including a sidebar narrower than the default minimum.
    drag(app, 460, 569, 0, -50)
    drag(app, 719, 200, 60, 0)
    rects["Animation"] = timeline_rect(app)
    assert rects["Animation"][2] > before[2]
    assert rects["Animation"][3] > before[3]
    layout = app._panel_layout
    layout.set_panel_open("Camera View", True)
    for _ in range(3):
        app.update_and_draw()
    assert layout.is_panel_open("Camera View")
    layout.set_panel_open("Camera View", False)
    assert timeline_rect(app) == rects["Animation"]
    for mode in (ke.UILayoutMode.VIEWER, ke.UILayoutMode.OVERLAY, ke.UILayoutMode.EDITOR):
        app.set_ui_layout_mode(mode)
        for _ in range(3):
            app.update_and_draw()
        assert app.get_ui_layout_mode() == mode
    assert timeline_rect(app) == rects["Animation"]


def check_layout_restore(app, rects, reset):
    layout = app._panel_layout
    if reset:
        assert timeline_rect(app) == rects["Layout"]
        assert not layout.is_panel_open("Inspector")
        click(app, 165, 10)
        click(app, 200, 335)  # View -> Reset Dock Layout
    for _ in range(3):
        app.update_and_draw()
    assert not layout.is_panel_open("Timeline") and layout.is_panel_open("Inspector")
    switch(app, "Animation")
    assert timeline_rect(app) == rects["Animation"]


def main():
    with isolated_preferences() as directory, patch.object(registry, "entry_points", return_value=[]):
        rects = {}
        start = ["--workspace", "Layout"]
        run_session(start, customize_layout, rects)
        assert preferences_path(directory).with_name("layout.ini").is_file()
        run_session(start, check_layout_restore, rects, True)
        run_session(start, check_layout_restore, rects, False)

    with isolated_preferences() as directory, patch.object(registry, "ADDON_DIR", directory):
        run_session([], check_welcome)
        run_session(["--studio"], check_studio)
        run_session([], check_workspaces, directory)
        root = directory / "local_demo"
        root.mkdir()
        (root / "addon.py").write_text('def register(editor): editor.register_workspace("Local")\n')
        run_session(["--workspace", "Layout"], check_folder, root)
        run_session(["--workspace", "Local"], check_unregister, root)
        imported = directory / "training.loaded"
        (directory / "training.py").write_text(
            'from pathlib import Path\n'
            'from kangengine_editor import EditorTool\n'
            'Path(__file__).with_suffix(".loaded").touch()\n'
            'def draw(app):\n'
            '    app.monitor_frame = app.timeline_frame()\n'
            '    app.monitor_calls = getattr(app, "monitor_calls", 0) + 1\n'
            'def fail(app):\n'
            '    app.fail_calls = getattr(app, "fail_calls", 0) + 1\n'
            '    raise ValueError("draw failed")\n'
            'def on_scene_replaced(app):\n'
            '    app.events.append("scene")\n'
            'def on_close(app):\n'
            '    app.events.append("close")\n'
            'def register(editor):\n'
            '    editor.register_tool("Background", EditorTool)\n'
            '    editor.register_tool("Foreground", EditorTool)\n'
            '    editor.register_panel("Training Monitor", draw)\n'
            '    editor.register_panel("Failure", fail)\n'
            '    editor.register_workspace("Training", left=("Training Monitor",), bottom="Timeline")\n'
        )
        run_session([], check_enable, directory)
        assert not imported.exists()
        (directory / "zbad.py").write_text(
            'def register(editor):\n'
            '    editor.register_panel("Partial", print)\n'
            '    editor.register_panel("Camera View", print)\n'
        )
        events = []
        run_session(
            ["--edit", str(directory / "test.bvh"), "--workspace", "Training",
             "--enable-addon", "zbad"],
            check_addon, directory, events,
        )
        assert events == ["scene", "close"]
        assert imported.exists()
        imported.unlink()
        (directory / "tabs.py").write_text(
            'def register(editor):\n'
            '    for i in range(6):\n'
            '        editor.register_workspace(f"Experiment workspace {i}")\n'
        )
        run_session(["--enable-addon", "tabs"], check_overflow, width=640)
        assert not imported.exists()
        run_session(["--enable-addon", "training", "--workspace", "Training"], check_reenabled)
    print("PASS: shared editor workspaces, add-ons, motion playback and physics restore")


if __name__ == "__main__":
    main()
