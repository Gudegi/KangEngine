"""Run the scene editor's physics preview with Newton XPBD on CPU."""

from kangengine.adapters.newton.force_drag import ForceDrag
from kangengine.adapters.newton.scene_runtime import NewtonSceneRuntime


def make_newton_solver(model):
    # XPBD keeps the lightweight stack stable at the same 240 Hz as PhysX.
    import newton

    return newton.solvers.SolverXPBD(model, iterations=10)


class NewtonPreview(NewtonSceneRuntime):
    """Apply editor drag forces at each tick and publish poses once per frame."""

    # Preview steps request contact geometry only, without CONTACT_F observables.
    has_contact_forces = False

    def __init__(self, root, dt):
        super().__init__(root, dt, "cpu", make_newton_solver)
        self._drag = None

    def advance(self, steps):
        if not self._session.valid:
            return False
        if steps:
            drag = self._drag
            dragging = drag is not None and drag.active
            for _ in range(steps):
                if dragging:
                    drag.apply(self.state)
                self.step()
            self.sync_after_simulation()
        return True

    def begin_drag(self, origin, point):
        if self._drag is None:
            self._drag = ForceDrag(self.model)
        self._drag.begin(self.state, origin, point)

    def update_drag(self, origin, target):
        if self._drag is not None:
            self._drag.update(origin, target)

    def end_drag(self):
        if self._drag is not None:
            self._drag.end()

    def release(self):
        self._drag = None
        super().release()
