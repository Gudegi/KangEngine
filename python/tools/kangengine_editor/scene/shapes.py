"""Author simple obstacles and matching collision geometry in native scenes."""

import math

import kangengine as ke
from kangengine import imgui

from .. import ui


def box_body(x: float, y: float, z: float) -> ke.asset.RigidDesc:
    # Mesh dimensions are full lengths, box colliders use half-extents.
    box = ke.asset.CollisionGeomDesc(
        type=ke.asset.CollisionGeomDescType.BOX,
        size=(x / 2, y / 2, z / 2),
        position=(0, 0, 0),
        quat_xyzw=(0, 0, 0, 1),
    )
    return ke.asset.RigidDesc(collision_geoms=[box])


def sphere_body(radius: float) -> ke.asset.RigidDesc:
    sphere = ke.asset.CollisionGeomDesc(
        type=ke.asset.CollisionGeomDescType.SPHERE,
        size=(radius, 0, 0),
        position=(0, 0, 0),
        quat_xyzw=(0, 0, 0, 1),
    )
    return ke.asset.RigidDesc(collision_geoms=[sphere])


_COLORS = {
    "Floor": ke.ColorType.LIGHT_GRAY,
    "Box": ke.ColorType.SEA_GREEN,
    "Stairs": ke.ColorType.STEEL_BLUE,
    "Sphere": ke.ColorType.ORANGE,
}


def add_menu(app):
    enabled = not (app._document_busy() or app.files.job or app.loading.job)
    for kind in _COLORS:
        if ui.menu_item(f"{kind}...", enabled):
            return AddShape(app, kind)


class AddShape:
    """Stage dimensions in scene units until the user confirms creation."""

    def __init__(self, app, kind):
        self.kind = kind
        self.up = 2 if app.up_axis == ke.UpAxis.Z else 1
        self.position = [0.0] * 3
        self.size = [0.6] * 3
        self.physics = "Static"
        self.error = ""
        if kind == "Floor":
            self.size = [6.0] * 3
            self.size[self.up] = 0.1
        elif kind == "Box":
            self.position[self.up] = 0.3
        elif kind == "Sphere":
            self.position[self.up] = 2.0
            self.radius = 0.15
            self.physics = "Dynamic"
        elif kind == "Stairs":
            self.steps = 5
            self.run = 0.32
            self.rise = 0.16
            self.width = 1.2

    def draw(self, app):
        return imgui._editor_dialog(f"Add {self.kind}", lambda: self._draw_fields(app))

    def _draw_fields(self, app):
        units = "m" if app.viewport_stage.units_per_meter == 1 else "scene units"
        anchor = {"Floor": "Top center", "Stairs": "Base center"}.get(self.kind, "Center")
        _, self.position = ui.vector3(f"{anchor} ({units})", self.position)
        if self.kind == "Stairs":
            self.steps = imgui._input_int("Steps", self.steps)
            _, self.run = ui.curve_value("Run per step", self.run, enter=False)
            _, self.rise = ui.curve_value("Rise per step", self.rise, enter=False)
            _, self.width = ui.curve_value("Width", self.width, enter=False)
            ui.hint(f"Climbs along +X. Total run {self.steps * self.run:g} {units}, "
                    f"height {self.steps * self.rise:g} {units}.")
        elif self.kind == "Sphere":
            _, self.radius = ui.curve_value(f"Radius ({units})", self.radius, enter=False)
        else:
            _, self.size = ui.vector3(f"Dimensions ({units})", self.size)

        options = ("Static", "Dynamic", "Visual only")
        if self.kind in ("Floor", "Stairs"):
            options = ("Static", "Visual only")
        ui.hint("Physics")
        self.physics = ui.choice("physics", options, self.physics, stretch=True)
        if self.error:
            ui.status(self.error, "danger")
        imgui.separator()
        action = ui.actions("Cancel", "Create", primary="Create")
        if action == "Create":
            try:
                self.create(app)
            except (ValueError, RuntimeError) as error:
                self.error = str(error)
                return False
        return action is not None

    def create(self, app):
        app.files.check_idle()
        if app._has_linked_stage:
            raise ValueError("Cannot add geometry to a linked USD scene.")
        if self.kind == "Stairs":
            if not 1 <= self.steps <= 64:
                raise ValueError("Choose 1 to 64 steps.")
            dimensions = (self.run, self.rise, self.width)
        elif self.kind == "Sphere":
            dimensions = (self.radius,)
        else:
            dimensions = self.size
        if not all(math.isfinite(x) and x > 0 for x in dimensions):
            raise ValueError("All dimensions must be positive and finite.")
        if not all(map(math.isfinite, self.position)):
            raise ValueError("Position must be finite.")

        path = f"/{self.kind}"
        suffix = 1
        while app.scene.get_prim_at_path(path) is not None:
            path = f"/{self.kind}_{suffix}"
            suffix += 1

        material = app.create_pbr_material(base_color=ke.preset_rgba(_COLORS[self.kind]))
        try:
            if self.kind == "Stairs":
                prim = app.scene.define_prim(path, ke.scene.PrimType.XFORM)
                prim.set_local_translation(self.position)
                for idx in range(self.steps):
                    height = (idx + 1) * self.rise
                    size = [self.run, self.width, self.width]
                    size[self.up] = height
                    position = [(idx - (self.steps - 1) / 2) * self.run, 0, 0]
                    position[self.up] = height / 2
                    self._box(app, f"{path}/Step_{idx + 1}", material, size, position)
            elif self.kind == "Sphere":
                mesh = ke.geometry.create_sphere_data(self.radius, 32, 16)
                prim = app.scene.add_mesh(path, mesh, material).prim
                prim.set_local_translation(self.position)
                if self.physics != "Visual only":
                    prim.set_rigid_body(sphere_body(self.radius), dynamic=self.physics == "Dynamic")
            else:
                position = self.position.copy()
                if self.kind == "Floor":
                    position[self.up] -= self.size[self.up] / 2
                prim = self._box(app, path, material, self.size, position)
        except Exception:
            # Never leave a partial staircase or a visual without its collider.
            if app.scene.get_prim_at_path(path) is not None:
                app.remove_prim(path)
            raise
        app.select_prim(prim)
        app.scene_edits.change_tree(path, created=True)

    def _box(self, app, path, material, size, position):
        prim = app.scene.add_mesh(path, ke.geometry.create_box_data(*size), material).prim
        prim.set_local_translation(position)
        if self.physics != "Visual only":
            prim.set_rigid_body(box_body(*size), dynamic=self.physics == "Dynamic")
        return prim
