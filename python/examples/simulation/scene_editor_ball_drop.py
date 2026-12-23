"""Author and preview a rigid body ball drop in the scene editor."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from kangengine_editor.scene.ball_drop import create_ball_drop
from kangengine_editor.scene.scene_editor import SceneEditor


class BallDrop(SceneEditor):
    """Drop a ball onto three blocks. Enter plays, Space steps and R resets."""

    def create_scene(self) -> None:
        create_ball_drop(self)


if __name__ == "__main__":
    BallDrop.main()
