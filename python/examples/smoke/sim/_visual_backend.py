"""Common setup for simulation visual backend checks."""

import argparse
from contextlib import contextmanager
from unittest.mock import patch

import kangengine as ke


def parse_renderer(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--renderer", choices=("native", "webgpu", "ovrtx"), default="native")
    return parser.parse_args().renderer


def initialize_app(app, renderer, camera_z):
    backend = {
        "native": ke.render.BackendType.OPENGL,
        "webgpu": ke.render.BackendType.WEBGPU,
        "ovrtx": None,
    }[renderer]
    app.initialize(
        width=320, height=240, hide_ui=True, headless=True, up_axis=ke.UpAxis.Z,
        renderer="native" if renderer == "webgpu" else renderer,
        graphics_backend_type=backend,
    )
    app.set_camera_view(position=(5, -8, 5), target=(0, 0, 1))
    if app.get_renderer().capabilities["view_environments"]:
        camera = app.scene.define_prim("/top", ke.scene.PrimType.CAMERA)
        camera.set_local_translation(ke.Vec3(0, 0, camera_z))
        camera.add_camera_component().set_perspective(60, 0.1, 100)


@contextmanager
def visual_transport(renderer, iteration):
    """Exercise both host staging and GPU mapping on the same small scene."""
    if renderer != "ovrtx" and iteration:
        limit = "_SHARED_MIN_MATRICES" if renderer == "webgpu" else "_DIRECT_MIN_ENVS"
        with patch(f"kangengine.visual._transform_output.{limit}", 1):
            yield False
    else:
        yield True


def buffer_identity(output):
    return (
        output.transforms.data_ptr(), output.host.data_ptr() if output.host is not None else None,
        tuple(id(desc) for desc in output.descriptors),
    )
