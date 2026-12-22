"""Exercise the Motion Editor's shared timeline using windowless ImGui input."""

from pathlib import Path
import sys
from unittest.mock import patch

import kangengine as ke
import numpy as np
from remote_ui_smoke import click, click_button, isolated_preferences, pointer, press, widget_position

from kangengine.animation._editing.motion_document import MotionDocument, Target, pose_keys

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools"))
from kangengine_editor.editor import Editor, parse_args


def drag(app, x, y, dx):
    before = app.tools["Edit"].edits
    pointer(app, x, y, 0)
    pointer(app, x, y, 1)
    pointer(app, x + dx // 2, y, 1)
    pointer(app, x + dx, y, 1)
    assert app.tools["Edit"].edits is before
    pointer(app, x + dx, y, 0)


def main():
    with isolated_preferences() as folder:
        check_timeline(folder)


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

        for key, frame in ((ke.keys.END, 89), (ke.keys.HOME, 0), (ke.keys.RIGHT, 1)):
            press(app, key)
            assert edit.frame == frame and app.is_simulation_paused()

        # Anchor the native ruler and tracks to the docked timeline toolbar.
        _, toolbar_y = widget_position(app, "Undo", "_editor_button")
        ruler_y = toolbar_y + 64
        pose_y = ruler_y + 34
        path_y = pose_y + 26

        # Fit clip spans the ruler between the legend and the right dock at FHD.
        ruler_left, ruler_right = 118, 1516
        frame_width = (ruler_right - ruler_left) / (edit.last_frame + 1)

        def frame_x(frame):
            return round(ruler_left + (frame + 0.5) * frame_width)

        # One drag moves the complete pose in one undo step.
        before = doc.edits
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
        click_button(app, "Redo", colored=True)
        retry = session.submit("editor_execute", request=request)
        app.update_and_draw()
        assert retry.result(timeout=1) == receipt
        assert {key.frame for key in doc.edits.keys} == {29}

        drag(app, frame_x(40), path_y, round(6 * frame_width))
        assert doc.edits.target(46, joint) is not None
        drag(app, frame_x(66), path_y, round(4 * frame_width))
        moved = doc.edits.target(69, joint)
        assert (moved.start, moved.end) == (69, 77)

        click(app, 510, toolbar_y + 36)  # Play
        assert not app.is_simulation_paused()
        click(app, frame_x(24), ruler_y)
        assert edit.frame == 24 and app.is_simulation_paused()
        click_button(app, "Add target", colored=True)
        assert doc.edits.target(24, joint) is not None
        click_button(app, "Delete target", colored=True)
        assert doc.edits.target(24, joint) is None

        saved = doc.edits
        click_button(app, "Back to Viewer", colored=True)
        assert app.active == "Viewer" and not app.playback_controller.has_targets
        click_button(app, "Resume Editing", colored=True)
        assert app.active == "Edit" and app.timeline_frame() == 24
        assert app.tools["Edit"].document is doc and doc.edits is saved

        # Drawing the timeline must not be necessary to wrap, seek, or stop.
        panel = edit.timeline.panel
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
            panel.set_current_frame(88)
            app.playback_controller.set_playing(True)
            with patch.object(app, "get_delta_time", return_value=1 / 30):
                app.update_and_draw()
            assert app.timeline_frame() == panel.current_frame() == edit.frame == 89
            assert app.is_simulation_paused() and not app.playback_controller.playing

        # Keep saving independent of Timeline visibility and the host file picker.
        path = directory / "timeline.npz"
        with (
            patch.object(ke.imgui, "open_save_dialog") as picker,
            patch.object(ke.imgui, "display_file_dialog", return_value=(False, None)) as dialog,
        ):
            app.update_and_draw()
            dialog.assert_not_called()
            click_button(app, "Save project", colored=True)
            with patch.object(doc, "save", side_effect=OSError("read-only")):
                dialog.return_value = (True, str(path))
                app.update_and_draw()
            assert "read-only" in edit.status and "retry" in edit.status
            dialog.return_value = (False, None)
            click_button(app, "Save project", colored=True)
            assert picker.call_args.args[-2:] == (str(directory.resolve()), path.name)
            app._panel_layout.set_panel_open("Timeline", False)
            dialog.reset_mock()
            dialog.return_value = (True, str(path))
            app.update_and_draw()
            dialog.assert_called_once_with("npz")

            with patch.object(ke.imgui, "text_wrapped", wraps=ke.imgui.text_wrapped) as text:
                app.update_and_draw()
                text.assert_any_call(f"Saved {path}")
            dialog.assert_called_once()

        assert not doc.history.dirty and not app._scene_open_warning()
        app.send_key_event(key=ke.keys.LEFT_CONTROL, down=True)
        press(app, ord("Z"))
        assert doc.history.dirty and app._scene_open_warning()
        press(app, ord("Y"))
        app.send_key_event(key=ke.keys.LEFT_CONTROL, down=False)
        assert not doc.history.dirty and doc.edits == saved
        reopened = MotionDocument.load(path)
        reopened.undo()
        assert reopened.edits == doc.edits
        np.testing.assert_array_equal(
            reopened.source.local_rotations_wxyz(), doc.source.local_rotations_wxyz()
        )
    finally:
        app.close()
    print("motion_timeline_smoke: PASS")


if __name__ == "__main__":
    main()
