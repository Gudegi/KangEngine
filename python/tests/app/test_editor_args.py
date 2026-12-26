"""Keep launch defaults independent of the selected workspace."""

from pathlib import Path
import sys
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from kangengine_editor import editor
from kangengine_editor.editor import parse_args


def test_welcome_only_for_interactive_launch_without_a_target():
    assert parse_args([]).welcome
    assert not parse_args(["--workspace", "Layout"]).welcome
    assert not parse_args(["robot.kscene"]).welcome
    assert not parse_args(["walk.kproj"]).welcome
    assert not parse_args(["--edit"]).welcome
    assert not parse_args(["--frames", "1"]).welcome
    assert not parse_args(["--studio"]).welcome


@pytest.mark.parametrize(
    "options, maximized",
    [
        ([], True),
        (["robot.kscene"], True),
        (["--workspace", "Retarget"], True),
        (["--studio"], True),
        (["--width", "1280"], False),
        (["--height", "800"], False),
        (["--width", "1920", "--height", "1080"], False),
        (["--viewer", "web"], False),
        (["--frames", "1"], False),
        (["--screenshot", "frame.png"], False),
        (["--headless", "--frames", "2"], False),
    ],
)
def test_maximize_only_interactive_desktop_by_default(monkeypatch, options, maximized):
    maximize = Mock()
    monkeypatch.setattr(editor.Editor, "_maximize_on_start", maximize)

    def check_launch(app, args):
        assert maximize.called == maximized

    monkeypatch.setattr(editor, "run_editor", check_launch)
    editor.main(options)


def test_animation_workspace_and_viewer_keep_their_own_defaults():
    editor = parse_args(["--workspace", "Animation"])
    viewer = parse_args(["--studio"])
    assert editor.workspace == viewer.workspace == "Animation"
    assert (editor.width, editor.height, editor.studio) == (1280, 800, False)
    assert (viewer.width, viewer.height, viewer.studio) == (1920, 1080, True)

    assert viewer.y_up and not editor.y_up
    scene = parse_args(["robot.kscene", "--workspace", "Animation", "--width", "900"])
    assert not scene.studio and not scene.y_up and scene.width == 900


def test_tool_launch_preserves_the_scene_axis_and_selects_the_tool_workspace():
    for flag, path in (("--motion", "walk.bvh"), ("--articulation", "robot.npz")):
        viewer = parse_args([flag, path])
        assert viewer.workspace == "Animation" and viewer.edit is None
        assert parse_args([flag, path, "--workspace", "Layout"]).workspace == "Layout"
    edit = parse_args(["--edit", "walk.bvh", "--still-frames", "15"])
    assert edit.workspace == "Animation" and edit.y_up and edit.still_frames == 15
    angle = parse_args(
        ["--retarget", "angle", "--motion", "walk.bvh", "--model", "robot.xml"]
    )
    assert angle.workspace == "Retarget" and angle.y_up
    assert angle.retarget_options["target_path"] == Path("robot.xml")
    assert not parse_args(["robot.kscene", "--edit"]).y_up
    assert not parse_args(["--retarget", "ik"]).y_up


@pytest.mark.parametrize(
    "options",
    [
        ["--edit", "--motion", "walk.bvh"],
        ["walk.kproj", "--edit"],
        ["walk.kproj", "--motion", "walk.bvh"],
        ["walk.kproj", "--articulation", "robot.npz"],
        ["walk.kproj", "--retarget", "angle"],
        ["--edit", "--renderer", "ovrtx"],
        ["--studio", "robot.kscene"],
        ["--studio", "--edit"],
        ["--studio", "--retarget", "ik"],
        ["--studio", "--viewer", "web", "--renderer", "ovrtx"],
        ["--retarget", "ik", "--model", "robot.xml"],
        ["--retarget", "ik", "--ascend-fps", "60"],
        ["--frames", "-1", "--headless"],
        ["--viewer", "scene"],
        ["--headless"],
        ["--viewer", "web", "--headless", "--screenshot", "preview.png"],
        ["--viewer", "web", "--renderer", "ovrtx"],
        ["robot.kscene", "--renderer", "ovrtx"],
    ],
)
def test_invalid_launch_options_fail_before_initialization(options):
    with pytest.raises(SystemExit) as error:
        parse_args(options)
    assert error.value.code == 2


def test_retarget_inputs_and_outputs():
    angle = parse_args([
        "--retarget", "angle", "--motion", "walk.bvh", "--model", "robot.xml",
        "--ascend-fps", "60", "--output", "result.bvh",
    ])
    assert angle.retarget_options == dict(
        source_path=Path("walk.bvh"), target_path=Path("robot.xml"),
        config_path=None, output_path=Path("result.bvh"), ascend_fps=60,
    )
    ik = parse_args([
        "--retarget", "ik", "--motion", "walk.fbx", "--config", "pair.json",
        "--output", "tuned.json", "--headless", "--frames", "2",
    ])
    assert ik.retarget_options == dict(
        source_path=Path("walk.fbx"), config_path=Path("pair.json"),
        output_path=Path("tuned.json"),
    )
    assert ik.headless and ik.frames == 2


def test_studio_accepts_robot_preview_and_custom_starting_tab():
    args = parse_args([
        "--studio", "--workspace", "Rendering", "--model", "robot.xml",
        "--articulation", "robot.npz", "--motion", "walk.bvh", "--width", "900",
    ])
    assert args.studio and args.y_up and args.workspace == "Rendering"
    assert (args.width, args.height) == (900, 1080)
    assert (args.model, args.articulation, args.motion) == ("robot.xml", "robot.npz", "walk.bvh")


@pytest.mark.parametrize(
    "options, app_type",
    [
        (["--renderer", "ovrtx"], editor.MotionViewer),
        (["--headless", "--screenshot", "frame.png"], editor.MotionViewer),
        (["--headless", "--frames", "2"], editor.Editor),
        (["--viewer", "web"], editor.Editor),
    ],
)
def test_studio_preview_modes(options, app_type, monkeypatch):
    def check_launch(app, args):
        assert isinstance(app, app_type)
        assert args.studio and args.y_up and args.workspace == "Animation"

    monkeypatch.setattr(editor, "run_editor", check_launch)
    editor.main(["--studio", *options])
