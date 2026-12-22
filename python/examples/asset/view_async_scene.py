"""Preview meshes and animated FBX characters with automatic App imports."""

import argparse
from pathlib import Path
from time import perf_counter

import kangengine as ke
from kangengine import imgui


class ScenePreview(ke.App):
    def __init__(
        self, source: Path, scale: float | None, *,
        character: bool = False, bind_fbx_path: Path | None = None,
    ):
        super().__init__()
        self.source = source
        self.scale = scale
        self.animated = character or bind_fbx_path is not None
        self.bind_fbx_path = bind_fbx_path
        self.character: ke.visual.SkinVisual | None = None
        self.request: ke.asset.AssetJob | None = None
        self.status = ""

    def setup(self):
        self.set_camera_view(position=(-3, 1.6, -0.5), target=(0, 1.3, 0))
        self.set_light_ambient(ke.Vec3(0.35, 0.35, 0.35))
        self._begin()

    def _begin(self):
        if self.animated:
            self.request = self.scene.add_fbx_character_async(
                "/preview", self.source,
                bind_fbx_path=self.bind_fbx_path, scale=self.scale,
            )
        else:
            self.request = self.assets.load_async(
                "/preview", self.source, scale=self.scale
            )

    def pre_render(self):
        if self.character is not None:
            self.character.apply_time(time=perf_counter() - self.started)
            return
        if self.request is None:
            return
        try:
            if not self.request.done():
                return
            asset = self.request.result()
            stage, count, _ = self.request.progress()
            if self.animated and stage == "ready":
                self.character = asset
                self.started = perf_counter()
                root = self.character.motion().root_translation(0)
                self.set_camera_view(
                    position=(root.x + 1, root.y + 0.5, root.z + 3),
                    target=(root.x, root.y, root.z),
                )
            self.status = f"Ready - {count} meshes" if stage == "ready" else "Cancelled"
        except (RuntimeError, ValueError) as error:
            self.status = str(error)
        self.request = None

    def render(self):
        imgui.begin("Scene import")
        imgui.text(self.source.name)
        if self.request is not None:
            stage, done, total = self.request.progress()
            imgui.text(f"{stage}  {done} / {total}" if total else stage)
            if imgui.button("Cancel"):
                self.request.cancel()
        else:
            imgui.text(self.status)
            if self.scene.get_prim_at_path("/preview") is None and imgui.button("Retry"):
                self._begin()
        imgui.end()

    def cleanup(self):
        self.request = None
        self.character = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="FBX, USD, OBJ, STL or triangle PLY")
    parser.add_argument("--scale", type=float, help="Override the file's import scale")
    parser.add_argument("--character", action="store_true", help="Play a skinned FBX")
    parser.add_argument("--webgpu", action="store_true", help="Use native WebGPU")
    parser.add_argument("--bind-fbx-path", type=Path, help="Load skin from a separate FBX")
    args = parser.parse_args()
    app = ScenePreview(
        args.source.expanduser().resolve(), args.scale, character=args.character,
        bind_fbx_path=args.bind_fbx_path.expanduser() if args.bind_fbx_path else None,
    )
    backend = ke.render.BackendType.WEBGPU if args.webgpu else ke.render.BackendType.OPENGL
    app.initialize(width=1280, height=800, up_axis=ke.UpAxis.Y, graphics_backend_type=backend)
    app.start()


if __name__ == "__main__":
    main()
