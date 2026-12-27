"""Share whole-clip preview and BVH output across animation tools."""

from contextlib import ExitStack
from pathlib import Path

from kangengine import animation, imgui
from kangengine.exports.bvh import _motion_to_bvh_bytes

from .commands import Command


_OUTPUT = Path("output/motions")
_EXPORT = "motion.export_mirrored"
_PREVIEW = "motion.preview_mirror"


def _write_new(clips):
    # Reserve both names before serializing. A collision must never replace a source BVH.
    created = []
    try:
        with ExitStack() as stack:
            streams = []
            for path, _ in clips:
                streams.append(stack.enter_context(path.open("xb")))
                created.append(path)
            for stream, (_, motion) in zip(streams, clips):
                stream.write(_motion_to_bvh_bytes(motion))
    except Exception:
        for path in created:
            path.unlink(missing_ok=True)
        raise


class MotionMirror:
    """Bind a rig to a document. Preview callbacks receive the displayed motion."""

    def __init__(self, motion, *, name=None, coordinates=animation.CoordinateSystem.Y_UP_Z_FORWARD,
                 preview=None, remote=False):
        self.name = name or Path(motion.motion_name()).stem
        self.coordinates = coordinates
        self.preview = preview
        self.remote = remote
        self.enabled = False
        self.dialog = None
        self.directory = _OUTPUT
        self.tone = "success"
        self.error = ""
        self.pairs = []
        try:
            self.pairs = animation.mirror_joint_pairs(motion.skeleton_tree)
        except ValueError as error:
            self.error = str(error)
        self.update(motion)

    def update(self, motion, *, check_export=None):
        """Replace the evaluated clip on the same rig after a committed edit."""
        self.motion = motion
        self.check_export = check_export
        self._mirrored = None
        self.status = ""
        if self.enabled:
            self.preview(self.mirrored())

    def mirrored(self):
        if self.error:
            raise ValueError(self.error)
        if self._mirrored is None:
            self._mirrored = animation.mirror_motion(self.motion, coordinates=self.coordinates)
        return self._mirrored

    def commands(self):
        operations = {
            _EXPORT: Command("Export mirrored BVH", {
                "filename": "new .bvh file name in output/motions",
                "both": "optional boolean, also save the unmirrored clip at filename",
            }, self._export, remote=self.remote, kind="export")
        }
        if self.preview:
            operations[_PREVIEW] = Command(
                "Preview mirrored motion", {"enabled": "boolean"}, self._preview,
                remote=self.remote, kind="view",
            )
        return operations

    def inspect(self, state, offset, limit):
        return dict(name=self.name, coordinates=self.coordinates.value,
                    frames=self.motion.num_frames(), fps=self.motion.fps(),
                    mirrored=self.enabled, error=self.error, pair_count=len(self.pairs),
                    pairs=self.pairs[offset:offset + limit])

    def _preview(self, origin, /, *, enabled):
        if type(enabled) is not bool:
            raise ValueError("Expected a boolean enabled flag")
        if enabled != self.enabled:
            self.preview(self.mirrored() if enabled else self.motion)
            self.enabled = enabled
        return dict(mirrored=enabled)

    def _export(self, origin, /, *, filename, both=False):
        if type(both) is not bool or not isinstance(filename, str):
            raise ValueError("Expected a BVH filename and a boolean both flag")
        path = Path(filename)
        if path.suffix.lower() != ".bvh":
            raise ValueError("Choose a .bvh file name")
        if origin != "ui":
            if path.name != filename or "\\" in filename:
                raise ValueError("Use a file name inside output/motions without directories")
            path = _OUTPUT / path
        if self.check_export:
            self.check_export()
        mirrored = self.mirrored()
        if both:
            clips = [(path, self.motion), (path.with_name(path.stem + "_mirrored.bvh"), mirrored)]
        else:
            clips = [(path, mirrored)]
        if path.parent == _OUTPUT:
            _OUTPUT.mkdir(parents=True, exist_ok=True)
        _write_new(clips)
        return dict(paths=[str(p.resolve()) for p, _ in clips])

    def draw(self, doc, *, menu=False, enabled=True):
        from . import ui

        if not menu:
            if self.error:
                ui.status(self.error, "warning")
                return
            imgui.begin_disabled(not enabled)
            if self.preview:
                current = "Mirrored" if self.enabled else "Original"
                selected = ui.choice("mirror", ("Original", "Mirrored"), current, caption="Preview")
                if selected != current:
                    try:
                        doc.ui(_PREVIEW, enabled=selected == "Mirrored")
                    except ValueError as error:
                        self.status = str(error)
                        self.tone = "danger"
            row = ui.ButtonRow(("Export Mirrored", "Export Both"))
        for both, label in ((False, "Export Mirrored"), (True, "Export Both")):
            if menu:
                clicked = ui.menu_item(label + "...", enabled and not self.error)
            else:
                clicked = row.button(label, tooltip=(
                    "Save the full clip and a second BVH with the _mirrored suffix"
                    if both else "Save the full mirrored clip as BVH"
                ))
            if clicked:
                self._open_dialog(label, both)
        if not menu:
            imgui.end_disabled()
            if self.status:
                ui.status(self.status, self.tone, single_line=True)
            elif not imgui._editor_brand():
                ui.hint("Export Both saves the original and mirrored BVHs.")
            if self.preview:
                self.draw_pairs()

    def draw_pairs(self):
        from . import ui

        if not self.pairs:
            return
        pairs = f"{len(self.pairs)} joint pairs"
        if imgui._editor_disclosure("Mirror##pairs" if imgui._editor_brand() else pairs, pairs):
            for first, second in self.pairs:
                ui.property_row(first.rsplit(":", 1)[-1], second.rsplit(":", 1)[-1])

    def _open_dialog(self, label, both):
        from .animation.retarget_editor_common import RetargetFileDialogs

        # Repeated exports should have a usable default even if only the sibling exists.
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            base = self.name
            suffix = 1
            while ((self.directory / f"{base}_mirrored.bvh").exists()
                   or (both and (self.directory / f"{base}.bvh").exists())):
                suffix += 1
                base = f"{self.name}_{suffix}"
        except OSError as error:
            self.status = str(error)
            self.tone = "danger"
            return
        filename = base + (".bvh" if both else "_mirrored.bvh")
        self.dialog = both
        RetargetFileDialogs.open_save(_EXPORT, label, "Motion{.bvh}", str(self.directory / filename))

    def process_dialog(self, doc):
        if self.dialog is None:
            return
        finished, filename = imgui.display_file_dialog(_EXPORT)
        if not finished:
            return
        both, self.dialog = self.dialog, None
        if not filename:
            return
        path = Path(filename).with_suffix(".bvh")
        self.directory = path.parent
        try:
            receipt = doc.ui(_EXPORT, filename=str(path), both=both)
            self.status = "Saved " + " and ".join(receipt["paths"])
            self.tone = "success"
        except ValueError as error:
            self.status = str(error)
            self.tone = "danger"
