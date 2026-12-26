"""Drop real local files into the standalone WASM viewer and check rendered pixels."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scene_input_smoke import main as run_browser
from smoke import wait_file


def validate(app, page, root, output, build):
    page.call("Runtime.enable")
    page.call("Page.enable")
    page.call(
        "Emulation.setDeviceMetricsOverride",
        width=1000,
        height=1000,
        deviceScaleFactor=1,
        mobile=False,
    )
    page.call(
        "Page.addScriptToEvaluateOnNewDocument",
        source="""
        window.socketCount = 0;
        window.WebSocket = class extends WebSocket {
            constructor(...args) { super(...args); socketCount++; }
        };
    """,
    )
    page.call("Page.navigate", url=f"http://127.0.0.1:{app._scene_stream.server.port}/")
    page.wait("window.viewer?.frames > 4")

    def settle():
        page.wait(f"viewer.frames > {page.evaluate('viewer.frames') + 3}")

    def gesture(x, y, dx=0, dy=0):
        page.call("Input.dispatchMouseEvent", type="mouseMoved", x=x, y=y)
        settle()
        page.call(
            "Input.dispatchMouseEvent",
            type="mousePressed",
            x=x,
            y=y,
            button="left",
            clickCount=1,
        )
        settle()
        if dx or dy:
            for i in range(1, 6):
                page.call(
                    "Input.dispatchMouseEvent",
                    type="mouseMoved",
                    x=x + dx * i / 5,
                    y=y + dy * i / 5,
                    buttons=1,
                )
                settle()
        page.call(
            "Input.dispatchMouseEvent",
            type="mouseReleased",
            x=x + dx,
            y=y + dy,
            button="left",
            clickCount=1,
        )
        settle()

    def drop(*paths, reject=False, animated=False):
        data = {
            "items": [],
            "files": [str(path.resolve()) for path in paths],
            "dragOperationsMask": 1,
        }
        for event in ("dragEnter", "dragOver", "drop"):
            page.call("Input.dispatchDragEvent", type=event, x=600, y=490, data=data)
        if reject:
            page.wait("viewer.inputError", allow_failure=True)
            assert page.evaluate(
                "viewer.state === 'ready' && !Module.FS.analyzePath('/import').exists"
            )
            return
        page.wait(f"viewer.asset === {json.dumps(paths[0].name)}", timeout=15)
        settle()
        assert not page.evaluate("Module.FS.analyzePath('/import').exists")
        if animated:
            assert page.evaluate(
                "viewer.batches > 0 && viewer.clip.count > 30 && viewer.clip.frame === 0"
            )
        else:
            assert page.evaluate("viewer.objects > 0 && !viewer.clip")
        image = page.screenshot(output / (paths[0].name + ".png"))
        pixels = np.asarray(image)[150:900, 240:710, :3]
        assert np.count_nonzero(np.any(pixels != pixels[0, 0], axis=2)) > 200, paths[0]
        return pixels

    def write(name, text):
        path = root / name
        path.write_text(text)
        return path

    obj = write(
        "plane.obj",
        """mtllib plane.mtl
v -1 -1 0
v 1 -1 0
v 1 1 0
v -1 1 0
vt 0 0
vt 1 0
vt 1 1
vt 0 1
usemtl red
f 1/1 2/2 3/3 4/4
""",
    )
    mtl = write("plane.mtl", "newmtl red\nKd 1 1 1\nmap_Kd red.png\n")
    texture = root / "red.png"
    Image.new("RGB", (4, 4), (255, 0, 0)).save(texture)
    pixels = drop(obj, mtl, texture)
    assert np.count_nonzero((pixels[:, :, 0] > 100) & (pixels[:, :, 1] < 20)) > 5000
    # Exercise the actual ImGui folder button and preserve a nested MTL texture path.
    folder = root / "nested"
    (folder / "textures").mkdir(parents=True)
    (folder / obj.name).write_bytes(obj.read_bytes())
    (folder / mtl.name).write_text(
        mtl.read_text().replace("red.png", "textures/red.png")
    )
    Image.new("RGB", (4, 4), (0, 255, 0)).save(folder / "textures/red.png")
    page.evaluate(
        "HTMLInputElement.prototype.click = function() { window.picker = this; }"
    )
    gesture(22, 52)
    gesture(65, 98)
    page.wait("window.picker?.webkitdirectory", timeout=3)
    picker = page.call("Runtime.evaluate", expression="picker")["result"]["objectId"]
    page.call("DOM.setFileInputFiles", objectId=picker, files=[str(folder)])
    page.wait("viewer.asset === 'nested/plane.obj'", timeout=5)
    settle()
    green = np.asarray(page.screenshot(output / "folder.png"))[150:900, 240:710, :3]
    assert np.count_nonzero((green[:, :, 1] > 100) & (green[:, :, 0] < 20)) > 5000
    drop(write("broken.obj", "v 0 0 0\nf 1 2 50\n"), reject=True)
    assert page.evaluate("viewer.asset === 'nested/plane.obj' && viewer.objects === 1")
    page.evaluate("viewer.inputError = ''")
    # Only the downloaded file is supplied when restoring the nested texture.
    page.call("Browser.setDownloadBehavior", behavior="allow", downloadPath=str(root))
    gesture(23, 52)
    gesture(70, 131)
    saved = wait_file(root / "scene.kscene")
    drop(obj, mtl, texture)
    restored = drop(saved)
    assert np.array_equal(restored, green)
    drop(
        write(
            "offset.stl",
            """solid tri
facet normal 0 0 1
outer loop
vertex 100 100 0
vertex 102 100 0
vertex 101 102 0
endloop
endfacet
endsolid tri
""",
        )
    )
    drop(
        write(
            "mesh.ply",
            """ply
format ascii 1.0
element vertex 3
property float x
property float y
property float z
element face 1
property list uchar int vertex_indices
end_header
-1 -1 0
1 -1 0
0 1 0
3 0 1 2
""",
        )
    )
    drop(
        write(
            "robot.xml",
            """<mujoco model="box"><worldbody><body name="base">
        <geom type="box" size="0.5 0.5 0.5"/></body></worldbody></mujoco>""",
        )
    )
    drop(
        write(
            "robot.urdf",
            """<robot name="simple"><link name="base"><visual>
        <geometry><box size="1 1 1"/></geometry></visual></link></robot>""",
        )
    )
    camera = page.camera()
    gesture(500, 507)
    page.wait("viewer.selectionVisible", timeout=4)
    gesture(271, 52)  # Edit Transform
    gesture(299, 52)  # Scale
    gesture(500, 507, -35)
    gesture(243, 52)  # Inspect
    scaled = np.asarray(page.screenshot(output / "scale.png"))[150:900, 240:710, :3]

    def area(image):
        return np.count_nonzero(np.any(image != image[0, 0], axis=2))

    original = np.asarray(Image.open(output / "robot.urdf.png"))[150:900, 240:710, :3]
    assert area(scaled) < 0.6 * area(original)
    gesture(271, 52)  # Edit restores the combined move and rotate handles.
    page.screenshot(output / "ring.png")
    gesture(556, 507, -10, 36)
    gesture(243, 52)
    rotated = np.asarray(page.screenshot(output / "rotate.png"))[150:900, 240:710, :3]
    assert page.camera() == camera
    assert np.count_nonzero(np.any(rotated != scaled, axis=2)) > 5000
    first = drop(Path("assets/external/Capoeira.fbx"), animated=True)
    assert not page.evaluate("viewer.selectionVisible")
    page.evaluate("Module._viewer_playback(2, 30)")
    page.wait("viewer.clip.frame === 30")
    pose = np.asarray(page.screenshot(output / "pose.png"))[150:900, 310:710, :3]
    assert np.count_nonzero(pose != first[:, 70:470]) > 5000
    gesture(135, 135)
    page.wait("viewer.clip.frame === 0")
    # Move off Reset so its tooltip cannot overlap the compared viewport pixels.
    page.call("Input.dispatchMouseEvent", type="mouseMoved", x=600, y=490)
    settle()
    assert np.array_equal(
        np.asarray(page.screenshot(output / "reset.png"))[150:900, 310:710, :3],
        first[:, 70:470],
    )
    gesture(40, 135)
    page.wait("viewer.clip.playing && viewer.clip.frame > 1")
    # Both entry points in this folder reuse relative meshes/*.STL paths.
    for model, row in [("g1_29dof.xml", 452), ("g1_29dof.urdf", 434)]:
        gesture(22, 52)
        gesture(65, 98)
        picker = page.call("Runtime.evaluate", expression="picker")["result"][
            "objectId"
        ]
        page.call(
            "DOM.setFileInputFiles",
            objectId=picker,
            files=[str(Path("assets/characters/g1").resolve())],
        )
        settle()
        page.screenshot(output / "models.png")
        gesture(400, row)
        page.wait(f"viewer.asset === 'g1/{model}'", timeout=10)
        settle()
        assert page.evaluate(
            'viewer.objects >= 29 && !viewer.clip && !Module.FS.analyzePath("/import").exists'
        )
        page.screenshot(output / (model + ".png"))
    assert page.evaluate("socketCount === 0")
    assert not page.errors, page.errors
    return {
        "adapter": page.evaluate("viewer.adapter"),
        "checks": [
            "OBJ/MTL texture",
            "nested folder",
            "embedded texture round trip",
            "ImGuizmo scale and rotate",
            "rejected asset retains scene",
            "STL camera fit",
            "PLY",
            "MJCF",
            "URDF",
            "FBX",
            "G1 model picker and STL references",
            "MEMFS cleanup",
            "no WebSocket",
        ],
    }


if __name__ == "__main__":
    run_browser(validate, "asset-smoke")
