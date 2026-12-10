"""Remote input and capture ownership across browser reconnects."""

from unittest.mock import Mock, patch

import numpy as np

from kangengine.app.remote_ui import RemoteUISession


def test_manual_frames_discard_stale_captures_and_reset_input():
    app = Mock(initial_width=640, initial_height=480)
    app.should_close.return_value = False
    first, second = object(), object()
    pixels = np.zeros((480, 640, 3), dtype=np.uint8)
    with patch("kangengine.app.remote_ui.RemoteUIServer") as server_type:
        server = server_type.return_value
        session = RemoteUISession(app, "127.0.0.1", 8080)
        server.snapshot.return_value = (first, 1, (640, 480), [])
        app.poll_ui_image.return_value = None
        session.before_frame()
        app.request_ui_image.return_value = 10
        session.after_frame()

        server.snapshot.return_value = (second, 3, (640, 480), [
            dict(type="key", key=32, down=True),
            dict(type="pointer", x=0.5, y=0.25, buttons=1, wheel=0),
        ])
        app.poll_ui_image.side_effect = [(10, pixels), None]
        session.before_frame()
        server.publish.assert_not_called()
        assert app.reset_remote_input.call_count == 2
        app.send_key_event.assert_called_once_with(key=32, down=True)
        app.send_pointer_event.assert_called_once_with(320, 120, 1, wheel_y=0)

        app.request_ui_image.return_value = 11
        session.after_frame()
        app.poll_ui_image.side_effect = [(11, pixels), None]
        session.before_frame()
        server.publish.assert_called_once_with(second, pixels)
        assert not session.requests
        session.close()
        server.close.assert_called_once()


def test_disconnected_loop_can_close_without_advancing():
    app = Mock(initial_width=640, initial_height=480)
    app.should_close.side_effect = [False, True]
    app.poll_ui_image.return_value = None
    with patch("kangengine.app.remote_ui.RemoteUIServer") as server_type:
        server_type.return_value.snapshot.return_value = (None, 0, (640, 480), [])
        session = RemoteUISession(app, "127.0.0.1", 8080)
        with patch("kangengine.app.remote_ui.time.sleep"):
            session.before_frame()
        app.resize_headless.assert_not_called()
        app.update_and_draw.assert_not_called()
        session.close()
