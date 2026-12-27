"""Viewport comparisons for motion tools sharing a skeleton and a frame clock."""

import numpy as np

from kangengine import imgui


class MotionReview:
    """Compare two clips on the same rig without creating extra scene actors."""

    def __init__(self, parents, fps):
        self.parents = np.asarray(parents, dtype=np.int32)
        self.view = "B Edited"
        self.ghosts = False
        self.trajectory = False
        self.clean_playback = True
        # Keep the default spacing consistent across clip sample rates.
        self.frames_per_second = max(1, round(fps))
        self.spacing = max(1, round(fps / 6))

    @property
    def original(self):
        return self.view == "A Original"

    def draw_controls(self):
        from . import ui

        brand = imgui._editor_brand()
        if brand and imgui.content_region_avail()[0] < 20 * ui.row_height():
            clicked = ui.button(f"Compare   /   {self.view}###compare", wide=True,
                                tooltip="Compare poses, show ghosts and review trajectories")
            if imgui._begin_key_menu(clicked, "Compare motion", anchored=True):
                try:
                    self._controls(popup=True, brand=True)
                finally:
                    imgui._end_key_menu()
        else:
            self._controls(popup=False, brand=brand)

    def _controls(self, *, popup, brand):
        from . import ui

        if not brand:
            ui.field_label("Compare", 18)
        self.view = ui.choice("review", ("A Original", "B Edited", "Overlay"), self.view)
        if not popup:
            ui.toolbar_divider()
            ui.same_line_if_fits("Ghosts", checkbox=True)
        _, self.ghosts = imgui.checkbox("Ghosts", self.ghosts)
        if self.ghosts or not brand:
            width = imgui.calc_text_size("000 frames")[0] * 1.5
            ui.same_line_if_fits("Frames", width)
            imgui.begin_disabled(not self.ghosts)
            imgui.set_next_item_width(width)
            _, self.spacing = imgui.slider_int("Frames##Ghost spacing", self.spacing, 1, self.frames_per_second)
            imgui.end_disabled()
        if not popup:
            ui.same_line_if_fits("Trajectory", checkbox=True)
        _, self.trajectory = imgui.checkbox("Trajectory", self.trajectory)
        if not popup:
            ui.same_line_if_fits("Clean playback", checkbox=True)
        _, self.clean_playback = imgui.checkbox("Clean playback", self.clean_playback)

    def draw_overlay(self, app, frame, source, edited, joint, *, playing, to_world=None):
        """Compare [frames, joints, 3] positions sampled on the same frame grid.

        Pass to_world to transform just the displayed samples into scene space.
        The caller displays the solid pose from source when original is true.
        """
        from . import ui

        if (playing and self.clean_playback) or (
            self.view == "B Edited" and not self.ghosts and not self.trajectory
        ):
            return

        def trace(points, focus, tone, *, first=None):
            if to_world:
                points = to_world(points)
            parents = self.parents if first is None else None
            imgui._motion_trace(app, points, focus, parents, tone, first or 0)

        positions = source if self.original else edited
        if self.view == "Overlay":
            trace(source[frame], joint, "primary")

        if self.ghosts:
            past, future = frame - self.spacing, frame + self.spacing
            if past >= 0:
                trace(positions[past], joint, "selected")
            if future < len(positions):
                trace(positions[future], joint, "warning")
            ui.viewport_pair(app, f"Past   {past}" if past >= 0 else "",
                             f"Future   {future}" if future < len(positions) else "")
        elif self.original:
            ui.viewport_pair(app, "A   /   Original", "")

        if self.trajectory:
            first = max(0, frame - self.frames_per_second)
            points = positions[first:frame + self.frames_per_second + 1, joint]
            trace(points, frame - first, "selected", first=first)
