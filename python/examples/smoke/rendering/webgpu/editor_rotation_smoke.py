"""Pick rotation rings under rotated, nonuniformly scaled and mirrored parents."""

import numpy as np

import kangengine as ke
from editor_workspace_smoke import (
    check_gizmo_drag, check_rotation_delta, drag, draw_frames, finish_project, run_session, select_gizmo,
)
from remote_ui_smoke import capture, click, isolated_preferences, pointer, press


def check_rotation(app, project, parent_scale):
    parent = app.scene.define_prim("/Group", ke.scene.PrimType.XFORM)
    parent.set_local_rotation_axis_angle([0, 0, 1], np.deg2rad(30))
    parent.set_local_scale(parent_scale)
    child = app.scene.add_mesh(
        "/Group/Ball", ke.geometry.create_sphere_data(0.13, 12, 8), app.create_standard_materials().common
    ).prim
    child.set_local_translation([0.5, 0.15, 0.25])
    child.set_local_rotation_axis_angle([0, 0, 1], np.deg2rad(30))
    parent.set_local_translation(([0, 0, 1] - np.asarray(child.compute_world_matrix())[:3, 3]).tolist())
    app.set_camera_view(position=[0, -3, 5], target=[0, 0, 1])
    select_gizmo(app, child)
    draw_frames(app, 8)
    app.save_project(project)
    finish_project(app)

    doc = app.scene_edits.doc
    count = len(doc.history.past)
    world = np.asarray(child.compute_world_matrix()).copy()
    local = np.asarray(child.compute_local_matrix()).copy()
    basis = local[:3, :3]

    def rotate(x, y, dx, dy, axis, *, in_world=False):
        moved_local, moved_world = check_gizmo_drag(app, child, x, y, dx, dy)
        # World and screen turns preserve the displayed shape. Local turns
        # preserve the child's own scale before the parent stretches it.
        if in_world:
            return check_rotation_delta(world, moved_world, axis, atol=2e-5)
        np.testing.assert_allclose(parent.compute_world_matrix() @ moved_local, moved_world, atol=1e-6)
        np.testing.assert_allclose(moved_world[:, 3], world[:, 3], atol=1e-6)
        return check_rotation_delta(local, moved_local, axis, atol=2e-5)

    # Layout at 1920 x 1080. The Y arrow and edge-on X ring approach the Z arc.
    world_z = rotate(728, 647, 32, -7, [0, 0, 1], in_world=True)
    click(app, 189, 237)
    assert app.get_gizmo_space() == ke.GizmoSpace.LOCAL
    if parent_scale[0] < 0:
        # Reflection in X must not reverse the mouse drag around Z.
        np.testing.assert_allclose(rotate(728, 647, 32, -7, basis[:, 2]), world_z.T, atol=1e-5)
        return

    # Sample the visible arc of each color, including a nearly edge-on Y ring.
    pixels = capture(app)
    for axis, (dx, dy), points in (
        (0, (16, 10), [(698, 503), (713, 510), (743, 532), (753, 542), (783, 586), (788, 596)]),
        (1, (-1, 15), [(732, 505), (722, 545), (714, 595), (713, 605), (712, 615), (711, 635)]),
        (2, (24, 0), [(673, 632), (688, 640), (703, 645), (728, 647), (753, 645), (773, 638)]),
    ):
        for x, y in points:
            assert np.argmax(pixels[y, x, :3]) == axis, (x, y)
            rotate(x, y, dx, dy, basis[:, axis])

    # A small transverse drag near the edge-on ring used to jump over 100 degrees.
    delta = rotate(713, 626, 16, -8, basis[:, 1])
    assert np.trace(delta) > 1 + 2 * np.cos(np.deg2rad(20))
    rotate(728, 661, 24, -3, [0, -0.6, 0.8], in_world=True)

    # The adjacent XZ plane must still translate within the drawn plane.
    drag(app, 695, 570, 20, 20)
    shift = np.asarray(child.compute_local_matrix())[:3, 3] - local[:3, 3]
    shift = np.linalg.solve(local[:3, :3], shift)
    assert abs(shift[1]) < 1e-5 and min(abs(shift[0]), abs(shift[2])) > 0.01
    doc.ui("history.undo")
    for x, buttons in ((698, 0), (698, 1), (722, 1)):
        pointer(app, x, 503, buttons)
    assert doc.preview
    press(app, ke.keys.ESCAPE)
    pointer(app, 722, 503, 0)
    assert not doc.preview and not app.project.dirty and len(doc.history.past) == count
    np.testing.assert_array_equal(child.compute_local_matrix(), local)


if __name__ == "__main__":
    # The pixel samples below target the original 16 px Dracula viewport.
    with isolated_preferences(theme=0) as directory:
        for scale in ([2, 1, 1], [-1, 1, 1]):
            run_session(["--workspace", "Layout"], check_rotation, directory / "rings.kproj", scale,
                        width=1920, height=1080)
    print("PASS: ring picking, local and world rotation, shear, reflection and history")
