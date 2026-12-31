"""Exercise the Motion Editor's shared timeline using windowless ImGui input."""

from pathlib import Path
import sys
from unittest.mock import patch

import kangengine as ke
import numpy as np
from remote_ui_smoke import (
    SHORTCUT_MODIFIER, capture, click, click_button, isolated_preferences, pointer, press, widget_position,
)

from kangengine.animation._editing.motion_document import MotionDocument, Target, pose_keys
from kangengine.animation._editing.sample_motion import walking_clip

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools"))
from kangengine_editor import ui
from kangengine_editor.editor import Editor, parse_args
from kangengine_editor.project_io import read_project
from kangengine_editor.workspaces import registry
from editor_workspace_smoke import draw_frames, finish_project, run_session


def saved_motion(path):
    with path.open("rb") as stream:
        project = read_project(stream)
    return MotionDocument.from_snapshot(project.motion_metadata, project.arrays, path.parent)


def drag(app, x, y, dx):
    before = app.tools["Edit"].edits
    pointer(app, x, y, 0)
    pointer(app, x, y, 1)
    pointer(app, x + dx // 2, y, 1)
    pointer(app, x + dx, y, 1)
    assert app.tools["Edit"].edits is before
    pointer(app, x + dx, y, 0)


def shortcut(app, letter):
    app.send_key_event(key=SHORTCUT_MODIFIER, down=True)
    app.update_and_draw()
    press(app, ord(letter))
    app.send_key_event(key=SHORTCUT_MODIFIER, down=False)
    app.update_and_draw()


def main():
    with isolated_preferences() as folder:
        check_timeline(folder)
    with isolated_preferences(theme=3, font_size=14):
        run_session(["--edit"], check_preview_actions, width=1512, height=949)
    with isolated_preferences(theme=3, font_size=14) as folder:
        # Fixed hit positions follow the original sample's hand trail.
        path = folder / "legacy.npz"
        MotionDocument(walking_clip()).save(path)
        run_session(["--edit", str(path)], check_path_playback, width=1512, height=949)
    with isolated_preferences(theme=3, font_size=14):
        run_session(["--edit"], check_key_toolbar, width=1512, height=949)
    with isolated_preferences(theme=3, font_size=14):
        run_session(["--edit"], check_compact_edit, width=640, height=480)
    # Preserve the 14 px Dracula add-on panel and contact track baseline.
    with isolated_preferences(font_size=14, theme=0) as folder, patch.object(registry, "ADDON_DIR", folder):
        (folder / "review.py").write_text(
            'from kangengine_editor import EditorTool\n'
            'def register(editor):\n'
            '    editor.register_workspace("Review", bottom="Timeline")\n'
            '    editor.register_tool("Notes", EditorTool)\n'
            '    editor.register_command("Notes", "review.move", lambda frame, delta: frame + delta,\n'
            '                            label="Move note", schema={"delta": "int"})\n'
        )
        check_addon_tracks()
    print("motion_timeline_smoke: PASS")


def start_preview(app):
    editor = app.tools["Edit"]
    local = np.asarray(editor.handle.get_local_translation())
    editor.handle.set_local_translation(ke.Vec3(*(local + [0.02, 0.02, 0])))
    draw_frames(app, 3)
    assert editor.pending is not None
    assert app.get_interaction_mode() == ke.InteractionMode.EDIT


def check_preview_actions(app):
    draw_frames(app, 5)
    editor = app.tools["Edit"]
    start_preview(app)

    # Both buttons must sit above the transform toolbar in the default KE docks.
    assert not editor.preview_in_header
    x, y = widget_position(app, "Apply##viewport", "_editor_button")
    right, top = widget_position(app, "Cancel##viewport", "_editor_button")
    assert x < 725 < right and y == top and 600 < y < 658 - 28
    before = editor.edits
    with patch.object(editor, "on_ray_picked", wraps=editor.on_ray_picked) as picked:
        click_button(app, "Cancel##viewport", colored=True)
        draw_frames(app, 3)
        assert editor.pending is None and editor.edits is before
        picked.assert_not_called()

    start_preview(app)
    click_button(app, "Apply##viewport", colored=True)
    draw_frames(app, 3)
    assert editor.pending is None and editor.edits.target(editor.frame, editor.joint_idx)

    # Refocusing the viewport must preserve the preview and restore its handle.
    start_preview(app)
    before = editor.edits
    pending = editor.pending
    click(app, 480, 330)
    draw_frames(app, 3)
    assert editor.pending is pending and app.get_selection().prim == editor.handle.prim
    press(app, ke.keys.ENTER)
    assert editor.pending is None and editor.edits is not before


def check_path_playback(app):
    draw_frames(app, 5)
    editor = app.tools["Edit"]
    assert editor.review.clean_playback and editor.trail.component.visible
    sample = editor._display_sample
    with patch.object(ke.animation.SkeletonMotion, "frame", side_effect=AssertionError("allocated pose")):
        for frame in (14, 27, 0):
            editor._seek(frame)
            app.update_and_draw()
            assert editor.frame == frame and editor._display_sample is sample
            np.testing.assert_allclose(
                sample.root_translation(), editor._view_motion().root_translations()[frame], atol=1e-6
            )
    press(app, ke.keys.SPACE)
    assert app.playback_controller.playing and not editor.handle.component.visible
    assert editor.trail.component.visible

    # Each checkbox controls its own geometry without interrupting playback.
    for label, path, handle in (
        ("Show path", False, False),
        ("Clean playback", False, True),
        ("Show path", True, True),
        ("Clean playback", True, False),
    ):
        x, y = widget_position(app, label, "checkbox")
        click(app, x + 5, y + 5)
        app.update_and_draw()
        assert app.playback_controller.playing
        assert editor.trail.component.visible == path
        assert editor.handle.component.visible == handle

    press(app, ke.keys.SPACE)
    assert not app.playback_controller.playing and editor.handle.component.visible
    assert editor.trail.component.visible

    # The Trail eye and Show path must both hide the line, dots and pick spheres.
    editor._seek(0)
    editor.trail.prim.set_visible(False)
    draw_frames(app, 3)
    hidden = capture(app)[405:455, 510:640]
    editor.trail.prim.set_visible(True)
    x, y = widget_position(app, "Show path", "checkbox")
    click(app, x + 5, y + 5)
    draw_frames(app, 3)
    np.testing.assert_array_equal(capture(app)[405:455, 510:640], hidden)
    click(app, x + 5, y + 5)
    draw_frames(app, 3)
    assert np.any(capture(app)[405:455, 510:640] != hidden)

    # Smaller dots retain the original frame indices and joint hit areas.
    x, y = widget_position(app, "Multi-select", "checkbox")
    click(app, x + 5, y + 5)
    click(app, 524, 411)
    click(app, 629, 435)
    assert editor.selected_frames == {60, 51} and editor.frame == 51
    editor._seek(0)
    draw_frames(app, 3)
    click(app, 858, 236)
    assert editor.names[editor.joint_idx] == "Head" and not editor.selected_frames


def check_key_toolbar(app):
    draw_frames(app, 5)
    editor = app.tools["Edit"]
    frame, joint = editor.frame, editor.joint_idx
    click_button(app, "Key pose", colored=True)
    draw_frames(app, 3)
    editor.key_tracks.select([("Pose", frame)])
    click_button(app, "Copy", colored=True)
    assert editor.key_tracks.tools.clipboard
    click_button(app, "Duplicate", colored=True)
    assert editor.edits.key(frame + 1, joint)
    click_button(app, "Undo", colored=True)
    assert editor.edits.key(frame, joint) and not editor.edits.key(frame + 1, joint)

    # In the narrower curve toolbar, history moves to the overflow menu.
    click_button(app, "Curves##timeline", colored=True)
    click_button(app, "Key tools...", colored=True)
    click_button(app, "Redo", colored=True)
    assert editor.edits.key(frame + 1, joint)


def check_compact_edit(app):
    draw_frames(app, 5)
    editor = app.tools["Edit"]
    frame = editor.frame
    compare_x, compare_y = widget_position(app, "Compare   /   B Edited###compare", "_editor_button")
    click(app, compare_x + 8, compare_y + 7)
    click_button(app, "A Original##review", colored=True)
    assert editor.review.original and editor.frame == frame
    click_button(app, "B Edited##review", colored=True)
    press(app, ke.keys.ESCAPE)
    assert not editor.review.original

    click_button(app, "Key tools...", colored=True)
    click_button(app, "Key pose", colored=True)
    assert editor.edits.key(frame, editor.joint_idx) is not None
    click_button(app, "Undo", colored=True)
    assert editor.edits.key(frame, editor.joint_idx) is None
    press(app, ke.keys.ESCAPE)
    # Return keyboard focus from Key tools to the viewport.
    click(app, 210, 200)
    start_preview(app)
    assert editor.preview_in_header
    # Both actions share the Compare row in the 640 x 480 KE layout.
    x, y = widget_position(app, "Apply##viewport", "_editor_button")
    right, top = widget_position(app, "Cancel##viewport", "_editor_button")
    assert 175 < x < right < 425 and y == top == compare_y
    click_button(app, "Cancel##viewport", colored=True)
    draw_frames(app, 3)
    assert editor.pending is None
    pointer(app, 210, 200, 0)
    start_preview(app)

    # The past and future labels fit beside the transform toolbar after canceling.
    press(app, ke.keys.BACKSPACE)
    assert editor.pending is None
    editor.timeline.panel.set_current_frame(10)
    editor.review.ghosts = True
    draw_frames(app, 3)
    bottom = capture(app)[242:282, :, :3]
    assert np.any(np.all(bottom[:, 172:262] == [155, 198, 180], axis=2))
    assert np.any(np.all(bottom[:, 334:424] == [240, 193, 126], axis=2))


def check_addon_tracks():
    app = Editor(parse_args(["--workspace", "Review", "--enable-addon", "review"]))
    try:
        app.initialize(width=1920, height=1080, headless=True, up_axis=ke.UpAxis.Y,
                       graphics_backend_type=ke.render.BackendType.WEBGPU)
        app.setup()
        tool = app.open_tool("Notes")
        tool.sequencer.set_motion("Take", 90, 30)
        review = ui.MotionReview([-1, 0], 30)
        review.ghosts = review.trajectory = True
        poses = np.zeros((90, 2, 3), dtype=np.float32)
        poses[:, 1, 1] = 1

        def overlay():
            review.draw_overlay(app, tool.sequencer.current_frame(), poses, poses, 1,
                                playing=tool.sequencer.is_playing())

        with (
            patch.object(tool, "draw_viewport_header", review.draw_controls),
            patch.object(tool, "draw_viewport_overlay", overlay),
            patch.object(ke.imgui, "_motion_trace", wraps=ke.imgui._motion_trace) as draw,
        ):
            for _ in range(5):
                app.update_and_draw()
            draw.reset_mock()
            app.update_and_draw()
            assert not tool._callback_error, tool._callback_error
            # Frame zero has no preceding ghost.
            assert draw.call_count == 2, draw.call_count

        def move(selection, delta):
            assert selection == {("Notes", 24)}
            tool.command_doc.ui("review.move", delta=delta)

        def install(frame):
            tool.key_tracks.set_tracks({"Notes": [(frame, frame)]}, move=move)

        contacts = ui.MotionContacts(walking_clip(), tool.sequencer)
        doc = tool.bind_commands(24, install=install, contacts=contacts)
        install(24)
        doc.ui("motion.set_contacts", enabled=True)
        with (
            patch.object(tool, "draw_viewport_overlay", lambda: contacts.draw_overlay(app)),
            patch.object(ke.imgui, "_contact_points", wraps=ke.imgui._contact_points) as points,
        ):
            app.update_and_draw()
            assert points.called and not tool._callback_error
        doc.ui("motion.set_contacts", enabled=False)
        for _ in range(5):
            app.update_and_draw()

        def measure():
            nonlocal bounds
            bounds = (*ke.imgui.cursor_screen_pos(), *ke.imgui.content_region_avail())

        bounds = None
        with patch.object(tool, "_draw_tracks", measure):
            app.update_and_draw()
        left, top, width, _ = bounds
        # At 14 px, leave the native eight-pixel gutter to the right of the ruler.
        legend = tool.sequencer.legend_width()
        step = (width - legend - 8) / 90
        y = top + 62
        x = left + legend + 24.5 * step
        pointer(app, x, y, 0)
        pointer(app, x, y, 1)
        pointer(app, x + 5 * step, y, 1)
        assert doc.preview and not doc.history.dirty
        pointer(app, x + 5 * step, y, 0)
        assert not tool._callback_error, tool._callback_error
        assert doc.history.state == 29 and tool.key_tracks.selection == {("Notes", 29)}
        doc.ui("history.undo")
        assert doc.history.state == 24

        # An add-on can switch the same widget to a scalar curve with its own units.
        changes = []
        previews = []
        activated = []
        tangents = []
        tangent_previews = []

        def preview_tangent(frame, side, slope):
            tangent_previews.append((frame, side, slope))
            if slope is not None:
                curve = ui.CubicCurve([24, 40], [0, 0], outgoing=[slope, None])
                samples = np.zeros(90)
                samples[24:41] = curve.segment(0, np.arange(24, 41))
                return samples

        def preview(selection, frames, value):
            previews.append((selection, frames, value))
            if frames or value:
                tool.key_tracks.preview_overlay("Balance", np.full(90, -value))
            return np.full(90, value)

        tool.key_tracks.set_curve(
            "Weight", np.zeros(90), [24, 40], unit="kg",
            overlays={
                "Balance": ui.CurveOverlay(np.linspace(0, 1, 90), [24], unit="m"),
                "Source": ui.CurveOverlay(np.zeros(90), unit="kg", reference=True),
            },
            activate=activated.append,
            tangents=ui.CubicCurve([24, 40], [0, 0]).tangents(),
            tangent=lambda *args: tangents.append(args),
            preview_tangent=preview_tangent,
            preview=preview,
            move=lambda keys, frames, value: changes.append((keys, frames, value)),
        )
        app.update_and_draw()
        click(app, left + 20, top + 70)
        click(app, left + 20, top + 94)
        assert activated == ["Balance"], activated
        center = top + bounds[3] / 2 + 6
        pointer(app, x - step, center - 30, 0)
        pointer(app, x - step, center - 30, 1)
        pointer(app, x + 17 * step, center + 30, 1)
        pointer(app, x + 17 * step, center + 30, 0)
        selection = {("Weight", 24), ("Weight", 40)}
        assert tool.key_tracks.selection == selection
        # The outgoing handle is four em to the right of this widely spaced key.
        tip = x + 4 * 14
        for cancel in (True, False):
            pointer(app, tip, center, 0)
            pointer(app, tip, center, 1)
            pointer(app, tip, center - 15, 1)
            assert doc.preview and tangent_previews[-1][:2] == (24, 1)
            if cancel:
                press(app, ke.keys.ESCAPE)
            pointer(app, tip, center - 15, 0)
            assert not doc.preview and tool.key_tracks.selection == selection
            if cancel:
                assert not tangents and tangent_previews[-1] == (24, 1, None)
        assert tangents == [tangent_previews[-1]] and tangents[0][-1] > 0
        assert not changes
        pointer(app, x, center, 0)
        pointer(app, x, center, 1)
        pointer(app, x + 2 * step, center - 20, 1)
        assert not changes and previews[-1][:2] == (selection, 2)
        press(app, ke.keys.ESCAPE)
        pointer(app, x + 2 * step, center - 20, 0)
        assert not changes and previews[-1] == (selection, 0, 0.0)
        pointer(app, x, center, 0)
        pointer(app, x, center, 1)
        pointer(app, x + 2 * step, center - 20, 1)
        pointer(app, x + 2 * step, center - 20, 0)
        assert changes == [previews[-1]] and changes[0][:2] == (selection, 2) and changes[0][2] > 0

        # An add-on can edit several signals and keep the source read-only.
        tool.key_tracks.set_curve(
            "Weight", np.zeros(90), [24], unit="kg",
            overlays={
                "Other": ui.CurveOverlay(np.zeros(90), [32], unit="kg", editable=True),
                "Source": ui.CurveOverlay(np.zeros(90), [30], unit="kg", reference=True),
            },
            move=lambda keys, frames, value: changes.append((keys, frames, value)),
        )
        app.update_and_draw()
        pointer(app, x - step, center - 30, 0)
        pointer(app, x - step, center - 30, 1)
        pointer(app, x + 10 * step, center + 30, 1)
        pointer(app, x + 10 * step, center + 30, 0)
        group = {("Weight", 24), ("Other", 32)}
        assert tool.key_tracks.selection == group
        pointer(app, x + 8 * step, center, 0)
        pointer(app, x + 8 * step, center, 1)
        pointer(app, x + 10 * step, center - 20, 1)
        pointer(app, x + 10 * step, center - 20, 0)
        assert changes[-1][:2] == (group, 2) and changes[-1][2] > 0
        tool.key_tracks.graph.maximized = True
        with patch.object(tool, "draw_graph_channels") as channels, patch.object(tool, "draw_graph_inspector") as inspector:
            for _ in range(3):
                app.update_and_draw()
            assert channels.called and inspector.called
        press(app, ke.keys.ESCAPE)
        assert not tool.key_tracks.graph.maximized
        assert tool.key_tracks.selection == {("Weight", 26), ("Other", 34)}
        tool.key_tracks.set_tracks({"Notes": [(24, 24)]}, locked={"Notes"}, move=move)
        app.update_and_draw()
        drag_start = doc.history.revision
        pointer(app, x, y, 1)
        pointer(app, x + step, y, 1)
        pointer(app, x + step, y, 0)
        assert doc.history.revision == drag_start and not tool.key_tracks.selection

        # Opt in without exposing the reference signal to clipboard actions.
        tracks = tool.key_tracks
        values = {("Weight", 24): ui.CurveKey(24, 0.0, "cubic", out_slope=0.25)}

        def install_curve():
            tracks.set_curve("Weight", np.zeros(90), [frame for _, frame in values],
                             overlays={"Source": ui.CurveOverlay(np.zeros(90), [30], reference=True)},
                             move=lambda *args: changes.append(args))

        def commit(action, before, after, overwrite):
            assert action == "paste" and not before and not overwrite
            values.update(after)
            install_curve()
            return after

        tracks.tools = ui.KeyTools(lambda selection: {k: values[k] for k in selection}, commit)
        install_curve()
        for _ in range(3):
            app.update_and_draw()
        # Measure the plot after the add-on toolbar takes its share of the height.
        draw_tools = tracks.edit_button

        def measure_tools():
            draw_tools()
            measure()

        with patch.object(tracks, "edit_button", measure_tools):
            app.update_and_draw()
        center += (bounds[1] - top) / 2
        click(app, x, center)
        shortcut(app, "A")
        assert tracks.selection == {("Weight", 24)}
        shortcut(app, "C")
        tool.sequencer.set_current_frame(40)
        shortcut(app, "V")
        assert values["Weight", 40].out_slope == 0.25
        assert tracks.selection == {("Weight", 40)}
        tracks.tools.snap_drag = True
        pointer(app, x, center, 0)
        pointer(app, x, center, 1)
        pointer(app, x + 5 * step, center, 1)
        pointer(app, x + 5 * step, center, 0)
        assert changes[-1][:2] == ({("Weight", 24)}, 6), changes[-1]
        assert tool.sequencer.current_frame() == 30

        # Switching to curves after framing a short interval ignores offscreen peaks.
        tracks.frame_range(24, 40)
        app.update_and_draw()
        samples = np.zeros(90)
        samples[-1] = 100
        tracks.set_curve("Load", samples, [], move=lambda *args: None)
        low, high = tracks.panel._curve_bounds()
        assert low < 0 < high < samples[-1]
        assert not tool._callback_error, tool._callback_error
    finally:
        app.close()


def check_timeline(directory):
    app = Editor(parse_args(["--edit"]))
    try:
        # Fixed viewport and default docks keep the ruler hit positions stable.
        app.initialize(
            width=1920, height=1080, headless=True, up_axis=ke.UpAxis.Y,
            graphics_backend_type=ke.render.BackendType.WEBGPU,
        )
        app.setup()
        edit = app.tools["Edit"]
        doc = edit.document
        joint = edit.joint_idx
        positions = doc.source.global_positions()[:, joint]
        edits = doc.edits.put_keys(pose_keys(doc.source, 24))
        edits = edits.put_target(Target(40, joint, tuple(positions[40].tolist()), 0, 61))
        pin = Target(65, joint, tuple(positions[65].tolist()), 65, 73, pinned=True)
        edit._commit(edits.put_target(pin))
        for _ in range(8):
            app.update_and_draw()

        for key, frame in ((ke.keys.END, edit.last_frame), (ke.keys.HOME, 0), (ke.keys.RIGHT, 1)):
            press(app, key)
            assert edit.frame == frame and app.is_simulation_paused()

        # Anchor the native ruler and tracks to the docked timeline toolbar.
        _, toolbar_y = widget_position(app, "Undo", "_editor_button")
        ruler_y = toolbar_y + 79
        pose_y = ruler_y + 35
        path_y = pose_y + 23

        # Fit clip spans the ruler between the legend and the right dock at FHD.
        left, _ = widget_position(app, "Keys##timeline", "_editor_button")
        ruler_left, ruler_right = left + edit.timeline.panel.legend_width(), 1559
        frame_width = (ruler_right - ruler_left) / (edit.last_frame + 1)

        def frame_x(frame):
            return round(ruler_left + (frame + 0.5) * frame_width)

        # Draw a playback loop backwards, then cancel a second range.
        panel = edit.timeline.panel
        panel.set_loop(False)
        app.send_key_event(key=ke.keys.LEFT_SHIFT, down=True)
        drag(app, frame_x(42), ruler_y, frame_x(16) - frame_x(42))
        assert panel.loop() and tuple(panel.loop_range()) == (16, 42) and edit.frame == 16
        pointer(app, frame_x(20), ruler_y, 1)
        pointer(app, frame_x(32), ruler_y, 1)
        press(app, ke.keys.ESCAPE)
        pointer(app, frame_x(32), ruler_y, 0)
        app.send_key_event(key=ke.keys.LEFT_SHIFT, down=False)
        assert tuple(panel.loop_range()) == (16, 42) and edit.frame == 16
        press(app, ke.keys.SPACE)
        assert panel.is_playing() and app.playback_controller.playing
        press(app, ke.keys.SPACE)
        assert not panel.is_playing()
        panel.clear_loop_range()

        # A mixed selection must move as one command or remain intact.
        before = doc.edits
        click_button(app, "Curves##timeline", colored=True)
        assert edit.mode == "FK" and edit.joint_idx == joint
        click_button(app, "Root##source", colored=True)
        assert edit.mode == "Root" and edit.joint_idx == 0
        click_button(app, "Insert Key", colored=True)
        assert doc.edits.key(16, -1, 0).interpolation == "single"
        assert not doc.edits.key(16, -1)
        undo = widget_position(app, "Undo", "_editor_button")
        shortcut(app, "C")
        assert edit.key_tracks.tools.clipboard
        assert widget_position(app, "Undo", "_editor_button") == undo
        for tab in ("Keys", "Curves"):
            click_button(app, tab + "##timeline", colored=True)
            with patch.object(ke.imgui, "_key_summary", wraps=ke.imgui._key_summary) as summary:
                app.update_and_draw()
                summary.assert_called_once_with(False, "X")
        click_button(app, "Undo", colored=True)
        click_button(app, "Pose##curve_layer", colored=True)
        click_button(app, "Key root", colored=True)
        assert doc.edits.key(16, -1) and not doc.edits.key(16, joint)
        click_button(app, "Undo", colored=True)
        click_button(app, "Rotation##source", colored=True)
        assert edit.mode == "FK" and edit.joint_idx == joint
        click(app, *widget_position(app, "Pin curve", "checkbox"))
        edit._select_joint(0, "Root")
        assert edit.channels.channel(edit) == joint
        click(app, *widget_position(app, "Pin curve", "checkbox"))
        assert edit.channels.channel(edit) == -1
        click_button(app, "Channels##timeline", colored=True)
        pointer(app, frame_x(20), pose_y - 9, 0)
        pointer(app, frame_x(20), pose_y - 9, 1)
        pointer(app, frame_x(28), path_y + 9, 1)
        labels = edit.tracks.labels
        assert edit.key_tracks.selection == {
            (labels["Rotation", joint], 24), (labels["Root", 0], 24)
        } and edit.frame == 16
        press(app, ke.keys.ESCAPE)
        pointer(app, frame_x(28), path_y + 9, 0)
        assert not edit.key_tracks.selection and edit.frame == 16
        drag(app, frame_x(24), pose_y, round(3 * frame_width))
        assert doc.edits.key(27, joint) and doc.edits.key(24, -1)
        click_button(app, "Undo", colored=True)
        assert doc.edits == before
        click_button(app, "Keys##timeline", colored=True)
        click(app, frame_x(24), pose_y)
        app.send_key_event(key=SHORTCUT_MODIFIER, down=True)
        click(app, frame_x(40), path_y)
        app.send_key_event(key=SHORTCUT_MODIFIER, down=False)
        selection = {("Pose", 24), ("Path", 40)}
        assert edit.key_tracks.selection == selection

        def focus_action(row):
            # Frame Range, Fit clip, Frame Selected, Play Selected in the Keys view.
            click(app, ruler_right - 25, toolbar_y + 48)
            click(app, ruler_right + 28, toolbar_y + 68 + row * 20)

        focus_action(3)
        assert panel.is_playing() and panel.loop_range() == (24, 40)
        assert (edit.range_start, edit.range_end) == (0, 60)
        press(app, ke.keys.SPACE)
        panel.clear_loop_range()
        edit._seek(40)
        pointer(app, frame_x(40), path_y, 1)
        pointer(app, frame_x(45), path_y, 1)
        press(app, ke.keys.ESCAPE)
        pointer(app, frame_x(45), path_y, 0)
        assert edit.frame == 40 and doc.edits is before and edit.key_tracks.selection == selection
        drag(app, frame_x(40), path_y, round(25 * frame_width))  # Outside the target range.
        assert edit.frame == 40 and doc.edits is before
        drag(app, frame_x(40), path_y, round(5 * frame_width))
        assert doc.edits.target(45, joint) and doc.edits.key(29, 0)
        # The frame input owns Delete and Space while typing.
        click(app, 850, toolbar_y + 48)
        press(app, ke.keys.DELETE)
        press(app, ke.keys.SPACE)
        assert not panel.is_playing() and doc.edits.target(45, joint) and doc.edits.key(29, 0)
        press(app, ke.keys.ESCAPE)
        click(app, frame_x(45), path_y)
        assert edit.key_tracks.selection == {("Path", 45)}
        focus_action(3)
        assert panel.loop_range() == (37, 53)
        press(app, ke.keys.SPACE)
        panel.clear_loop_range()
        edit._seek(45)
        press(app, ke.keys.DELETE)
        assert not doc.edits.target(45, joint) and doc.edits.key(29, 0)
        click_button(app, "Undo", colored=True)
        assert doc.edits.target(45, joint)
        click_button(app, "Undo", colored=True)
        assert doc.edits == before

        # The same location offers a different action once the marker exists.
        def context_action(label):
            x = frame_x(33)
            for buttons in (0, 2, 0):
                pointer(app, x, pose_y, buttons)
            x, y = widget_position(app, label, "_menu_item")
            click(app, x + 8, y + 6)
            app.update_and_draw()

        context_action("Key pose")
        assert doc.edits.key(33, 0)
        drag(app, frame_x(24), pose_y, round(9 * frame_width))
        assert doc.edits.key(24, 0) and doc.edits.key(33, 0)
        context_action("Delete pose keys")
        assert doc.edits == before
        click_button(app, "Prev key", colored=True)
        assert edit.frame == 24
        click_button(app, "Next key", colored=True)
        assert edit.frame == 40

        x = frame_x(24)
        pointer(app, x, ruler_y, 0)
        app.send_pointer_event(x=x, y=ruler_y, buttons=0, wheel_y=3)
        app.update_and_draw()
        assert not panel._view()[3]
        click(app, x, ruler_y)
        assert edit.frame == 24
        first = panel._view()[0]
        pointer(app, x, ruler_y, 4)
        pointer(app, x - 100, ruler_y, 4)
        pointer(app, x - 100, ruler_y, 0)
        assert panel._view()[0] > first
        focus_action(1)
        assert panel._view()[3] and panel._view()[0] == 0

        # One drag moves the complete pose in one undo step.
        drag(app, frame_x(24), pose_y, round(5 * frame_width))
        assert {key.frame for key in doc.edits.keys} == {29}
        session = app.automation
        history = doc.history
        request = dict(
            app_session_id=session.app_session_id, document_id=edit.command_doc.id,
            request_id="undo-timeline", expected_revision=history.revision, command="history.undo", args={},
        )
        # Retrying an in-flight request must not undo a second edit.
        undo = session.submit("editor_execute", request=request)
        retry = session.submit("editor_execute", request=request)
        app.update_and_draw()
        receipt = undo.result(timeout=1)
        assert receipt == retry.result(timeout=1) and receipt["status"] == "applied", receipt
        assert receipt["processed_before_frame_id"] < app.frame_index
        assert doc.edits == before and edit.result.edits is doc.edits
        assert edit.key_tracks.selection == {("Pose", 24)}
        click_button(app, "Redo", colored=True)
        assert edit.key_tracks.selection == {("Pose", 29)}
        retry = session.submit("editor_execute", request=request)
        app.update_and_draw()
        assert retry.result(timeout=1) == receipt
        assert {key.frame for key in doc.edits.keys} == {29}

        drag(app, frame_x(40), path_y, round(6 * frame_width))
        assert doc.edits.target(46, joint) is not None
        drag(app, frame_x(66), path_y, round(4 * frame_width))
        moved = doc.edits.target(69, joint)
        assert (moved.start, moved.end) == (69, 77)

        # Play
        click(app, 735, toolbar_y + 48)
        assert not app.is_simulation_paused()
        click(app, frame_x(24), ruler_y)
        assert edit.frame == 24 and app.is_simulation_paused()
        click_button(app, "Add target", colored=True)
        assert doc.edits.target(24, joint) is not None
        click_button(app, "Delete target", colored=True)
        assert doc.edits.target(24, joint) is None

        saved = doc.edits
        # Exercise the same three export commands without opening a file dialog.
        with patch.object(edit, "_export_bvh") as export, patch.object(edit.mirror, "_open_dialog") as mirror:
            for label in ("Export BVH", "Export Mirrored", "Export Both"):
                click_button(app, "Export...", colored=True)
                x, y = widget_position(app, label + "...", "_menu_item")
                click(app, x + 10, y + 7)
            export.assert_called_once_with()
            assert [call.args for call in mirror.call_args_list] == [
                ("Export Mirrored", False), ("Export Both", True),
            ]
        assert doc.edits is saved
        click_button(app, "Back to Viewer", colored=True)
        assert app.active == "Viewer" and not app.playback_controller.has_targets
        click_button(app, "Resume Editing", colored=True)
        assert app.active == "Edit" and app.timeline_frame() == 24
        assert app.tools["Edit"].document is doc and doc.edits is saved

        # Drawing the timeline must not be necessary to wrap, seek, or stop.
        for visible in (False, True):
            app._panel_layout.set_panel_open("Timeline", visible)
            panel.set_loop(True)
            panel.set_loop_range(10, 62)
            panel.set_current_frame(0)
            app.playback_controller.set_playing(True)
            with patch.object(app, "get_delta_time", return_value=float(np.float32(2.1))):
                app.update_and_draw()
            assert app.timeline_frame() == panel.current_frame() == edit.frame == 10
            panel.set_loop(False)
            panel.set_current_frame(edit.last_frame - 1)
            app.playback_controller.set_playing(True)
            with patch.object(app, "get_delta_time", return_value=1 / 30):
                app.update_and_draw()
            assert app.timeline_frame() == panel.current_frame() == edit.frame == edit.last_frame
            assert app.is_simulation_paused() and not app.playback_controller.playing

        # Keep saving independent of Timeline visibility and the host file picker.
        path = directory / "timeline.kproj"
        with (
            patch.object(ke.imgui, "open_save_dialog") as picker,
            patch.object(ke.imgui, "display_file_dialog", return_value=(False, None)) as dialog,
        ):
            app.update_and_draw()
            dialog.assert_not_called()
            shortcut(app, "S")
            picker.assert_called_once()
            with patch.object(doc, "capture", side_effect=OSError("read-only")):
                dialog.return_value = (True, str(path))
                app.update_and_draw()
            assert "read-only" in app.files.error and app.project.path is None
            with patch.object(ke.imgui, "_project_prompt", return_value="Cancel"):
                app.update_and_draw()
            dialog.return_value = (False, None)
            click_button(app, "Save project", colored=True)
            assert picker.call_args.args[-1] == "untitled.kproj"
            app._panel_layout.set_panel_open("Timeline", False)
            dialog.reset_mock()
            dialog.return_value = (True, str(path))
            app.update_and_draw()
            dialog.assert_called_once_with("project_save")
            finish_project(app)
            assert app.project.path == path
            dialog.assert_called_once()

        assert not doc.history.dirty and not app._scene_open_warning()
        app.send_key_event(key=SHORTCUT_MODIFIER, down=True)
        press(app, ord("Z"))
        assert doc.history.dirty and app._scene_open_warning()
        press(app, ord("Y"))
        app.send_key_event(key=SHORTCUT_MODIFIER, down=False)
        assert not doc.history.dirty and doc.edits == saved
        with patch.object(ke.imgui, "open_save_dialog") as picker:
            shortcut(app, "Z")
            assert doc.history.dirty
            shortcut(app, "S")
            finish_project(app)
            assert not doc.history.dirty and saved_motion(path).edits == doc.edits
            shortcut(app, "Y")
            shortcut(app, "S")
            finish_project(app)
            picker.assert_not_called()
        assert doc.edits == saved
        reopened = saved_motion(path)
        reopened.undo()
        assert reopened.edits == doc.edits
        np.testing.assert_array_equal(
            reopened.source.local_rotations_wxyz(), doc.source.local_rotations_wxyz()
        )

        # The native file picker must honor a new absolute filename outside its current folder.
        copy = directory / "copies" / "walk.kproj"
        copy.parent.mkdir()
        app.send_key_event(key=ke.keys.LEFT_SHIFT, down=True)
        shortcut(app, "S")
        app.send_key_event(key=ke.keys.LEFT_SHIFT, down=False)
        app.update_and_draw()
        # File Name in the centered FHD dialog.
        click(app, 805, 676)
        shortcut(app, "A")
        app.send_text_input(text=str(copy))
        app.update_and_draw()
        # OK
        click(app, 694, 710)
        finish_project(app)
        assert app.project.path == copy and saved_motion(copy).edits == saved
    finally:
        app.close()


if __name__ == "__main__":
    main()
