"""Check inclusive loop ranges without a graphics context or physics reset."""

from ctypes import c_float
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import kangengine as ke
from kangengine.app.playback_controller import PlaybackController


def make_editor():
    motion = SimpleNamespace(duration=lambda: 9.9, fps=lambda: 10, num_frames=lambda: 100)
    return ke.motion_module.MotionEditor(motion)


@pytest.mark.parametrize("embedded", [False, True])
@pytest.mark.parametrize("fps", [23.976, 29.97, 30, 30.01, 59.94, 60, 120])
def test_timeline_seeks_at_the_source_rate(monkeypatch, fps, embedded):
    motion = SimpleNamespace(
        duration=lambda: 9999 / fps, fps=lambda: fps, num_frames=lambda: 10000
    )
    editor = ke.motion_module.MotionEditor(motion)

    # Only replace the ImGui draw call. Let the real panel drive the player.
    def seek(panel):
        panel.set_current_frame(frame)
        return "", False

    method = "_build_timeline" if embedded else "build_panel"
    monkeypatch.setattr(type(editor.panel), method, seek)
    for frame in (63, 0, 123, 1925, 7777, 9999):
        editor._render_timeline(embedded=embedded)
        assert editor.panel.current_frame() == editor.player.frame_index == frame
        assert not editor.player.playing

    editor.set_playing(True)
    editor.panel.set_loop_range(9997, 9999)
    editor.update(1.5 / fps)
    assert editor.player.frame_index == 9997


@pytest.mark.parametrize("frames, expected", [(120, 125), (121, 127)])
def test_mixed_rates_cover_exact_and_partial_final_samples(frames, expected):
    panel = ke.MotionSequencerPanel()
    panel.set_motions(["source", "fast"], [frames, 125], [24, 25])
    assert panel._frame_spec() == (expected, 25.0)
    panel.set_current_frame(expected)
    assert panel.current_frame() == expected - 1
    assert panel._source_frame(frames, 24) == frames - 1


@pytest.mark.parametrize("frames, fps", [(31, 29.97), (62, 59.94), (25, 23.976)])
def test_fractional_rates_have_no_extra_frame(frames, fps):
    panel = ke.MotionSequencerPanel()
    panel.set_motion("source", frames, fps)
    panel.set_current_frame(frames)
    assert panel.current_frame() == frames - 1
    assert panel._frame_spec()[0] == frames

    panel.set_motions(["source", "fast"], [frames, 1], [fps, 2 * fps])
    assert panel._frame_spec()[0] == 2 * frames


@pytest.mark.parametrize("fps", [23.976, 29.97, 30, 59.94, 120])
@pytest.mark.parametrize("loop", [True, False])
def test_panel_and_player_agree_through_last_interval(fps, loop):
    panel = ke.MotionSequencerPanel()
    panel.set_motion("motion", 90, fps)
    panel.set_loop(loop)
    count, rate = panel._frame_spec()
    assert rate == fps
    player = ke.motion_module.MotionPlayer(89 / rate, rate, count, loop=loop)
    for sample, frame in (
        (35.75, 35),
        (75, 75),
        (89.75, 89),
        (89.9999999, 89),
        (90, 0 if loop else 89),
        (270, 0 if loop else 89),
        (305.75, 35 if loop else 89),
    ):
        panel.set_current_time(sample / rate)
        player.reset()
        player.playing = True
        player.update(sample / rate)
        assert player.playing == (loop or sample < count - 1)
        assert player.time == pytest.approx(panel.current_time())
        assert panel.current_frame() == player.frame_index == frame


@pytest.mark.parametrize("fps", [30, 59.94, 60])
def test_explicit_float_bounds_match_inclusive_panel_range(fps):
    panel = ke.MotionSequencerPanel()
    panel.set_motion("clip", 100, fps)
    panel.set_loop(True)
    panel.set_loop_range(7, 63)
    player = ke.motion_module.MotionPlayer(99 / fps, fps, 100)
    bounds = tuple(c_float(value).value for value in panel._loop_range_seconds())
    panel.set_playing(True)
    for step, expected in ((0, 7), (56, 63), (1, 7), (114, 7)):
        panel._advance(step / fps)
        player.update(step / fps, loop_range=bounds)
        assert panel.current_frame() == player.frame_index == expected
        assert panel.current_time() == player.time == expected / fps


@pytest.mark.parametrize("bounds", [None, (10, 69)])
def test_incremental_playback_wraps_exactly_once_per_lap(bounds):
    panel = ke.MotionSequencerPanel()
    panel.set_motion("source", 90, 30)
    player = ke.motion_module.MotionPlayer(89 / 30, 30, 90)
    start, end = bounds or (0, 89)
    if bounds:
        panel.set_loop_range(*bounds)
    panel.set_current_time(start / 30)
    player.set_frame(start)
    for _ in range(3):
        for expected in range(start, end + 1):
            assert panel.current_frame() == player.frame_index == expected
            panel.set_current_time(panel.current_time() + 1 / 30)
            player.update(1 / 30, loop_range=panel._loop_range_seconds())


@pytest.mark.parametrize("loop", [True, False])
def test_longer_track_keeps_editor_clock_running_past_source(loop):
    editor = make_editor()
    editor.panel.set_motions(["slow", "fast"], [100, 400], [10.0, 20.0])
    editor.player.loop = loop
    editor.update(12.25)
    assert editor.player.time == 12.25
    assert editor.player.frame_index == (22 if loop else 99)


@pytest.mark.parametrize("sample,expected", [(62.9999995, 62), (c_float(2.1).value * 30, 10)])
def test_hidden_timeline_matches_player_before_and_after_draw(monkeypatch, sample, expected):
    editor = ke.motion_module.MotionEditor(
        SimpleNamespace(duration=lambda: 89 / 30, fps=lambda: 30, num_frames=lambda: 90)
    )
    panel = editor.panel
    panel.set_loop_range(10, 62)
    editor.update(sample / 30)
    assert editor.player.frame_index == panel.current_frame() == expected
    time = editor.player.time
    monkeypatch.setattr(type(panel), "_build_timeline", lambda panel: ("", False))
    motion_id = panel._motion_id
    assert not editor._render_timeline(embedded=True, motion_name="Renamed")[0]
    assert panel.current_time() == editor.player.time == time
    assert panel._motion_id == motion_id and panel.loop_range() == (10, 62)


@pytest.mark.parametrize("fps", [23.976, 30, 59.94, 120])
def test_non_looping_end_stops_without_drawing(fps):
    editor = ke.motion_module.MotionEditor(
        SimpleNamespace(duration=lambda: 89 / fps, fps=lambda: fps, num_frames=lambda: 90)
    )
    controller = PlaybackController()
    controller.add_target(editor)
    editor.player.loop = False
    for _ in range(89):
        editor.update(1 / fps)
    assert editor.player.frame_index == editor.panel.current_frame() == 89
    assert not (editor.player.playing or editor.panel.is_playing() or controller.playing)
    assert not editor.update(1 / fps)


@pytest.mark.parametrize("loop,expected", [(True, 0), (False, 89)])
def test_initial_time_uses_requested_loop_mode(loop, expected):
    player = ke.motion_module.MotionPlayer(89 / 30, 30, 90, time=3, loop=loop)
    assert player.frame_index == expected


@pytest.mark.parametrize("fps", [23.976, 24, 29.97, 30, 30.01, 59.94, 60, 90, 120, 144])
def test_incremental_boundaries_on_short_and_long_ranges(fps):
    panel = ke.MotionSequencerPanel()
    panel.set_motion("source", 300, fps)
    for start, end in ((0, 299), (10, 62), (67, 67), (250, 299)):
        panel.set_loop_range(start, end)
        for speed in (0.5, 1.0, 2.0, 7.5):
            panel.set_current_frame(start)
            panel.set_time_scale(speed)
            panel.set_playing(True)
            for tick in range(1, 1201):
                panel._advance(1 / fps)
                expected = start + int(tick * speed) % (end - start + 1)
                assert panel.current_frame() == expected

    panel.set_loop(False)
    panel.set_current_frame(0)
    panel.set_time_scale(1.0)
    panel.set_playing(True)
    for _ in range(299):
        panel._advance(1 / fps)
    assert panel.current_frame() == 299 and not panel.is_playing()


def test_hidden_seek_and_transport_share_state():
    editor = make_editor()
    editor.set_playing(False)
    editor.player.set_frame(75)
    assert editor.panel.current_frame() == editor.player.frame_index == 75
    editor.panel.set_current_frame(35)
    assert editor.player.frame_index == 35
    editor.panel.set_time_scale(0.5)
    editor.panel.set_loop(False)
    editor.panel.set_playing(True)
    editor.update(0.2)
    assert editor.player.frame_index == 36 and not editor.player.loop
    assert editor.player.time_scale == 0.5
    editor.reset()
    assert editor.player.time == editor.panel.current_time() == 0


def test_mixed_rate_seek_uses_the_shared_clock(monkeypatch):
    editor = make_editor()
    editor.panel.set_motions(["slow", "fast"], [100, 200], [10.0, 20.0])
    monkeypatch.setattr(
        type(editor.panel), "build_panel", lambda panel: panel.set_current_frame(63)
    )
    assert editor.render_panel()
    assert editor.player.time == 63 / 20
    assert editor.player.frame_index == 31


def test_python_panel_keeps_view_and_module_controls(monkeypatch):
    editor = make_editor()
    editor.first_frame = 10
    editor.fit_to_content = False
    editor.render_modules_ui = Mock(return_value=True)
    editor.update_modules = Mock()

    def draw(panel):
        assert panel._view() == (10, True, -1, False)
        panel._set_view(20, False, 0, False)
        return "", False

    monkeypatch.setattr(type(editor.panel), "_build_timeline", draw)
    assert editor.render_panel_py()
    assert editor.first_frame == 20 and not editor.is_expanded
    assert editor.selected_track_idx == 0 and not editor.fit_to_content
    editor.render_modules_ui.assert_called_once()
    editor.update_modules.assert_called_once()


def test_panel_includes_last_frame_and_preserves_overshoot():
    panel = make_editor().panel
    panel.set_loop_range(start_frame=10, end_frame=12)
    assert panel.loop_range() == (10, 12)
    panel.set_current_time(1.2)
    assert panel.current_frame() == 12
    panel.set_current_time(1.3)
    assert panel.current_time() == pytest.approx(1.0)
    panel.set_current_time(2.05)
    assert panel.current_time() == pytest.approx(1.15)
    panel.set_current_time(0.1)
    assert panel.current_frame() == 10


def test_paused_seek_and_disabled_loop_do_not_enforce_range():
    panel = make_editor().panel
    panel.set_loop_range(10, 12)
    panel.set_current_frame(frame=80)
    panel.set_current_time(8.0)
    assert panel.current_frame() == 80
    panel.set_loop(False)
    panel.set_playing(True)
    panel.set_current_time(8.1)
    assert panel.current_frame() == 81
    assert panel.loop_range() == (10, 12)
    panel.set_loop(True)
    panel.clear_loop_range()
    panel.set_current_time(10.1)
    assert panel.current_time() == pytest.approx(0.1, abs=1e-6)


@pytest.mark.parametrize("start,end", [(-1, 12), (13, 12), (0, 100)])
def test_invalid_ranges_leave_existing_bounds_unchanged(start, end):
    panel = make_editor().panel
    panel.set_loop_range(10, 12)
    with pytest.raises(ValueError, match="Loop range"):
        panel.set_loop_range(start, end)
    assert panel.loop_range() == (10, 12)


def test_single_frame_range_and_new_motion_reset():
    panel = make_editor().panel
    panel.set_loop_range(10, 10)
    panel.set_current_time(1.15)
    assert panel.current_frame() == 10
    panel.set_motion("new", 5, 10.0)
    assert panel.loop_range() is None
    panel.set_loop_range(0, 0)
    panel.clear_motions()
    assert panel.loop_range() is None


def test_editor_loops_without_rendering_or_playback_state_changes():
    editor = make_editor()
    app = Mock()
    app.is_simulation_paused.return_value = False
    controller = PlaybackController(app)
    controller.add_target(editor)
    editor.panel.set_loop_range(10, 12)
    editor.player.time = 1.2
    assert editor.update(0.1)
    assert editor.player.time == pytest.approx(1.0)
    assert editor.update(1.05)
    assert editor.player.time == pytest.approx(1.15)
    assert controller.playing and editor.player.playing
    app.set_simulation_paused.assert_not_called()
    editor.set_playing(False)
    editor.player.set_frame(80)
    assert not editor.update(1.0)
    assert editor.player.time == 8.0


def test_editor_range_uses_panel_frame_rate_for_mixed_tracks():
    editor = make_editor()
    editor.panel.set_motions(["slow", "fast"], [100, 200], [10.0, 20.0])
    editor.panel.set_loop_range(20, 25)
    editor.player.time = 1.25
    editor.update(0.1)
    assert editor.player.time == pytest.approx(1.05)


def test_player_whole_motion_loop_and_non_looping_behavior_are_preserved():
    editor = make_editor()
    editor.player.time = 9.9
    editor.update(0.2)
    assert editor.player.time == pytest.approx(0.1)
    editor.panel.set_loop_range(10, 12)
    editor.player.loop = False
    editor.player.time = 9.8
    editor.update(1.0)
    assert editor.player.time == 9.9
