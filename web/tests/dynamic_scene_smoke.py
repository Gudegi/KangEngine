"""Verify browser instances, GPU skinning, and deformation without a server GPU."""

import runpy
import struct
import time
from pathlib import Path

import kangengine as ke
import numpy as np
from kangengine.render._scene_packet import EXTENSION, HEADER, encode_packet
from PIL import Image
from scene_input_smoke import apply_packet, capture
from scene_input_smoke import main as run_browser
from websockets.sync.client import connect


def validate(app, page, root, output, build):
    server = app._scene_stream.server
    page.call("Runtime.enable")
    page.call("Page.enable")
    page.call("Page.navigate", url=f"http://127.0.0.1:{server.port}/?stream=ws&ui=0")
    material = app.create_pbr_material(base_color=[0.15, 0.8, 0.25, 1])
    mesh = ke.geometry.create_cube_data(0.6)
    original = np.asarray(mesh.vertices).copy()
    system = app.get_scene_render_system()
    external = app.scene.add_mesh(
        "/external",
        mesh,
        material,
        transform_source=ke.render.TransformSource.EXTERNAL_BUFFER,
    )
    transforms = np.tile(np.eye(4, dtype=np.float32), (2, 1, 1))
    transforms[:, 3, 0] = [-0.8, 0.8]
    system.update_instances(external.component, transforms)

    timings = []

    def draw(name):
        started = time.perf_counter()
        app.draw_frame()
        timings.append((time.perf_counter() - started) * 1000)
        sequence = server.snapshot.sequence
        page.wait(f"window.viewer?.sequence === '{sequence}' && viewer.frames > 3")
        return capture(page, output / f"{name}.png")

    before = draw("external-initial")
    initial = server.snapshot
    assert app.get_graphics_device() is None
    assert page.evaluate("viewer.batches") == 1
    app.draw_frame()
    assert server.snapshot is initial
    external.prim.set_local_translation(ke.Vec3(100, 0, 0))
    assert draw("external-owner-moved").tobytes() == before.tobytes()
    transforms[0, 3, 1] = 0.8
    system.update_instances(external.component, transforms)
    moved = draw("external-moved")
    assert moved.tobytes() != before.tobytes()
    pose_packet = encode_packet(server.snapshot, initial)
    assert HEADER.unpack_from(pose_packet)[5:7] == (0, 0)
    assert EXTENSION.unpack_from(pose_packet, HEADER.size) == (0, 1, 0, 0)
    external.set_visible(False)
    assert draw("external-hidden").tobytes() != moved.tobytes()
    external.set_visible(True)
    system.set_instance_colors(external.component, [[1, 0, 0, 1], [0, 0, 1, 1]])
    colored = draw("external-colors")
    assert colored.tobytes() != moved.tobytes()
    # Source-backed batch textures must survive replacement and release safely.
    previous_texture_image = colored
    for i, rgb in enumerate(([255, 255, 0], [255, 255, 255], [20, 30, 255])):
        texture_path = output / f"batch-texture-{i}.png"
        Image.fromarray(np.full((4, 4, 3), rgb, dtype=np.uint8)).save(texture_path)
        material.texture_resources = {
            "base_color_texture": app.resources.register_texture_source(
                f"batch_texture_{i}", str(texture_path), srgb=True
            )
        }
        textured = draw(f"batch-texture-{i}")
        assert textured.tobytes() != previous_texture_image.tobytes()
        previous_texture_image = textured
    material.texture_resources = {}
    assert draw("batch-texture-cleared").tobytes() == colored.tobytes()

    # Versioned CPU storage is copied only after the producer marks it ready.
    source = ke.physics.GpuArrayView()
    source.ptr = transforms.ctypes.data
    source.memory_type = ke.physics.SimMemoryType.CPU_HOST
    source.dtype = ke.physics.SimDType.FLOAT32
    source.shape = list(transforms.shape)
    source.version = 1
    source.set_owner(transforms)
    descriptor = ke.render.ExternalBufferDesc(
        view=source, sync_policy=ke.render.ExternalSyncPolicy.VERSIONED
    )
    system.set_external_buffer(external.component, descriptor)
    stable = draw("cpu-version-1")
    retained = server.snapshot
    retained_packet = encode_packet(retained)
    transforms[1, 3, 1] += 0.8
    system.set_external_buffer(external.component, descriptor)
    assert draw("cpu-unpublished").tobytes() == stable.tobytes()
    assert server.snapshot is retained
    source.version = 2
    descriptor.view = source
    system.set_external_buffer(external.component, descriptor)
    assert draw("cpu-version-2").tobytes() != stable.tobytes()
    assert encode_packet(retained) == retained_packet, (
        "Snapshot changed after producer mutation"
    )

    # The server must reject a GPU pointer before any implicit download or dereference.
    source.memory_type = ke.physics.SimMemoryType.CUDA_DEVICE
    source.device_id = 0
    descriptor.view = source
    try:
        system.set_external_buffer(external.component, descriptor)
    except (RuntimeError, ValueError) as error:
        assert "explicit synchronized CPU snapshot" in str(error), error
    else:
        raise AssertionError("CUDA buffer was silently accepted")
    external.update_geometry(original + [0, 0.4, 0])
    deformed = draw("external-deformed")
    external.update_geometry(original)
    assert draw("external-restored").tobytes() != deformed.tobytes()
    np.testing.assert_array_equal(mesh.vertices, original)
    external.remove()
    draw("external-removed")
    assert not server.snapshot.meshes and not server.snapshot.batches

    # Static SceneGraph deformation also preserves the authored mesh resource.
    ordinary = app.scene.add_mesh("/ordinary", mesh, material)
    undeformed = draw("ordinary-initial")
    ordinary.update_geometry(original + [0, 0.7, 0])
    changed = draw("ordinary-deformed")
    assert changed.tobytes() != undeformed.tobytes()
    ordinary.update_geometry(original)
    assert draw("ordinary-restored").tobytes() == undeformed.tobytes()
    np.testing.assert_array_equal(mesh.vertices, original)
    ordinary.remove()
    draw("ordinary-removed")

    cube_asset = runpy.run_path(
        str(
            Path(__file__).resolve().parents[2]
            / "python/examples/smoke/rendering/skinning_backend_smoke.py"
        )
    )["cube_asset"]
    first = ke.visual.SkinnedSurface.create(
        app, "/skin_a", cube_asset(), material=material
    )
    second = first.create_instance("/skin_b")
    for surface, x in ((first, -0.8), (second, 0.8)):
        for prim in surface.prims:
            prim.set_local_translation(ke.Vec3(x, 0, 0))
    original_skin = np.asarray(first.prims[0].resolve_mesh_data().vertices).copy()
    skinned = draw("skins-initial")
    baseline = server.snapshot
    assert (
        len(baseline.skins) == 1
        and len(baseline.meshes) == 1
        and len(baseline.batches) == 2
    )
    app.draw_frame()
    assert server.snapshot is baseline, "Unchanged skins produced another update"
    invalid = bytearray(encode_packet(baseline))
    skin_offset = invalid.index(next(iter(baseline.skins.values())))
    struct.pack_into("<I", invalid, skin_offset + 16, 0xFFFFFFFF)
    assert "skin source" in apply_packet(page, invalid)
    page.evaluate("viewer.inputError = ''")
    assert (
        capture(page, output / "invalid-skin-retained.png").tobytes()
        == skinned.tobytes()
    )
    joints = np.eye(4, dtype=np.float32)[None]
    joints[0, 1, 3] = 0.8
    first.update_joint_matrices(joints)
    posed = draw("skins-independent-pose")
    assert posed.tobytes() != skinned.tobytes()
    skin_packet = encode_packet(server.snapshot, baseline)
    assert HEADER.unpack_from(skin_packet)[5:7] == (0, 0)
    assert EXTENSION.unpack_from(skin_packet, HEADER.size) == (0, 1, 0, 0)
    assert (
        sum(
            baseline.batches[key] != value
            for key, value in server.snapshot.batches.items()
        )
        == 1
    )
    first.update_bind_geometry(first.asset.positions + [0, 0.35, 0])
    bind_changed = draw("skin-bind-deformed")
    assert bind_changed.tobytes() != posed.tobytes()
    first.reset_bind_geometry()
    assert draw("skin-bind-restored").tobytes() == posed.tobytes()
    np.testing.assert_array_equal(
        first.prims[0].resolve_mesh_data().vertices, original_skin
    )

    # Reconnect must restore both independent palettes and shared skin definitions.
    page.call("Page.reload")
    restored = draw("skins-reconnected")
    assert restored.tobytes() == posed.tobytes()
    assert page.evaluate("viewer.batches") == 2
    with connect(f"ws://127.0.0.1:{server.port}/ws", proxy=None) as slow:
        old = HEADER.unpack_from(slow.recv(timeout=5))
        first.remove()
        draw("skin-a-removed")
        joints[0, 1, 3] = 0.4
        second.update_joint_matrices(joints)
        draw("skin-b-updated")
        slow.send(struct.pack("<Q", old[3]))
        delta = slow.recv(timeout=5)
        assert EXTENSION.unpack_from(delta, HEADER.size)[2] == 1
        slow.send(delta[12:20])
    second.remove()
    draw("skins-removed")
    assert (
        not server.snapshot.skins
        and not server.snapshot.meshes
        and not server.snapshot.batches
    )

    fbx_path = Path(__file__).resolve().parents[2] / "assets/external/Capoeira.fbx"
    fbx = {"tested": False}
    if fbx_path.is_file():
        result = ke.asset.FBXLoader.parse(
            fbx_path=str(fbx_path), clip_index=0, fps=-1, scale=0.01
        )
        character = ke.visual.SkinnedSurface.create_from_fbx_result(
            app, "/character", result, material=material, use_imported_materials=False
        )
        character.apply_state(result.motion.sample(time=0, loop=False))
        fbx_before = draw("fbx-initial")
        fbx_initial = server.snapshot
        character.apply_state(result.motion.sample(time=0.8, loop=False))
        fbx_after = draw("fbx-posed")
        assert fbx_before.tobytes() != fbx_after.tobytes()
        fbx_delta = encode_packet(server.snapshot, fbx_initial)
        assert HEADER.unpack_from(fbx_delta)[5:7] == (0, 0)
        assert EXTENSION.unpack_from(fbx_delta, HEADER.size)[0] == 0
        fbx = {
            "tested": True,
            "full_bytes": len(encode_packet(fbx_initial)),
            "pose_bytes": len(fbx_delta),
            "batches": len(fbx_initial.batches),
        }
        character.remove()
        draw("fbx-removed")
    assert not page.errors, page.errors
    return {
        "adapter": page.evaluate("viewer.adapter"),
        "server_gpu": False,
        "checks": [
            "ExternalBuffer ownership/colors/visibility",
            "versioned CPU snapshots",
            "explicit CUDA boundary",
            "SceneGraph/ExternalBuffer deformation",
            "shared skin source and independent palettes",
            "bind deformation",
            "reconnect",
            "slow-client deletion",
            "resource removal",
        ],
        "external_pose_bytes": len(pose_packet),
        "skin_pose_bytes": len(skin_packet),
        "fbx": fbx,
        "server_draw_ms": {
            "median": float(np.median(timings)),
            "p95": float(np.percentile(timings, 95)),
        },
    }


if __name__ == "__main__":
    run_browser(validate, "dynamic-smoke")
