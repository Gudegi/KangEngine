"""Shared rigid body sample for the editor and the standalone example."""

import kangengine as ke


def create_ball_drop(app):
    # Author the starting poses. Play creates the temporary physics world.
    app.set_camera_view(position=[3, -6, 3], target=[0, 0, 1.1])
    floor_size = (8, 8, 0.2)
    floor = app.scene.add_mesh(
        path="/Floor",
        mesh_data=ke.geometry.create_box_data(*floor_size),
        material=app.create_pbr_material(),
    ).prim
    floor.set_local_translation(ke.Vec3(0, 0, -floor_size[2] / 2))
    floor.set_rigid_body(box_body(*floor_size), dynamic=False)

    side = 0.5
    cube = ke.geometry.create_cube_data(scale=side)
    block = box_body(side, side, side)
    colors = (ke.ColorType.ROYAL_BLUE, ke.ColorType.PASTEL_BLUE, ke.ColorType.SEA_GREEN)
    for i, color in enumerate(colors):
        prim = app.scene.add_mesh(
            path=f"/Block_{i}",
            mesh_data=cube,
            material=app.create_pbr_material(base_color=ke.preset_rgba(color)),
        ).prim
        prim.set_local_translation(ke.Vec3(0, 0, (i + 0.5) * side))
        prim.set_rigid_body(block, dynamic=True)

    # Drop the ball just past the top edge so it hits the stack off center.
    radius = 0.3
    ball = app.scene.add_mesh(
        path="/Ball",
        mesh_data=ke.geometry.create_sphere_data(radius, 32, 16),
        material=app.create_pbr_material(base_color=ke.preset_rgba(ke.ColorType.ORANGE)),
    ).prim
    ball.set_local_translation(ke.Vec3(0.4, 0, 2.6))
    sphere = ke.asset.CollisionGeomDesc(
        type=ke.asset.CollisionGeomDescType.SPHERE,
        size=(radius, 0, 0),
        position=(0, 0, 0),
        quat_xyzw=(0, 0, 0, 1),
    )
    ball.set_rigid_body(ke.asset.RigidDesc(collision_geoms=[sphere]), dynamic=True)
    app.select_prim(ball)


def box_body(x: float, y: float, z: float) -> ke.asset.RigidDesc:
    # Mesh dimensions are full lengths, box colliders use half-extents.
    box = ke.asset.CollisionGeomDesc(
        type=ke.asset.CollisionGeomDescType.BOX,
        size=(x / 2, y / 2, z / 2),
        position=(0, 0, 0),
        quat_xyzw=(0, 0, 0, 1),
    )
    return ke.asset.RigidDesc(collision_geoms=[box])
