"""Keep a sparse set of edited prim paths, including their authored local operations."""

from collections import deque
from dataclasses import dataclass, field, replace
from itertools import islice
from sys import getsizeof

import numpy as np

from kangengine._edit_history import EditHistory
from kangengine.app.mcp.authoring import _static_ancestry, _update_transform
from kangengine.app.mcp.inspection import _resolve_prim

from ..commands import Command, Rejected
from .timeline import SceneTimeline


def _within(path, root):
    return path == root or path.startswith(root + "/")


@dataclass
class _Branch:
    path: str
    native: object
    # Reserve the original edit index for this object even if its path is reused.
    original: dict = field(default_factory=dict)
    state: dict = field(default_factory=dict)


@dataclass(frozen=True)
class _TreeChange:
    branch: _Branch
    present: bool
    generation: int


@dataclass(frozen=True)
class _Move:
    source: str
    destination: str
    index: int | None
    value: object
    generation: int

    def remap(self, path):
        return self.destination + path[len(self.source):] if _within(path, self.source) else path


class _KeyRemoval(dict):
    """Remember the playhead if removing the last track releases the scene clock."""

    def __init__(self, values, frame):
        super().__init__(values)
        self.frame = frame


class SceneHistory(EditHistory):
    """Keep the current scene index in memory and store only changed paths per entry."""

    def __init__(self):
        super().__init__({})
        self.track_revision = 0
        self._saved = {}
        self.original = {}
        self.modified = set()
        self.deleted = False
        self._external = self._generation = 0
        self._saved_structure = self.structural_revision

    @property
    def structural_revision(self):
        # Untracked edits must stay dirty even after navigating the tree history.
        return self._external, self._generation

    def _entry_size(self, before, after):
        if isinstance(before, _Move):
            return getsizeof(before) + getsizeof(before.value)
        if isinstance(before, _TreeChange):
            return getsizeof(before) + getsizeof(before.branch.native)
        # Ordinary property edits share the immutable track across both states.
        size = getsizeof(before) + getsizeof(after)
        for path, value in before.items():
            size += getsizeof(value)
            if not value.shares_track(after[path]):
                size += value.track_bytes
        return size

    def begin(self):
        return {}

    def changed(self, patch):
        return bool(patch)

    def current(self, path):
        return self.state.get(path, self.original[path])

    def commit(self, patch, label, origin):
        before = {path: self.current(path) for path in patch}
        if isinstance(patch, _KeyRemoval):
            before = _KeyRemoval(before, patch.frame)
        return self._push(before, patch, label, origin)

    def commit_tree(self, branch, present, label):
        before = _TreeChange(branch, not present, self._generation)
        after = _TreeChange(branch, present, self.revision + 1)
        return self._push(before, after, label, "ui")

    def commit_move(self, source, destination, old_index, value, label):
        before = _Move(destination, source, old_index, self.current(source), self._generation)
        after = _Move(source, destination, None, value, self.revision + 1)
        return self._push(before, after, label, "ui")

    def _advance(self, patch):
        if isinstance(patch, _Move):
            # Older entries still use their original paths when Undo reaches them.
            for mapping in (self.original, self.state):
                for path in list(mapping):
                    destination = patch.remap(path)
                    if destination != path:
                        mapping[destination] = mapping.pop(path)
            if patch.value == self.original[patch.destination]:
                self.state.pop(patch.destination, None)
            else:
                self.state[patch.destination] = patch.value
            self._generation = patch.generation
            self.revision += 1
            self._compare_saved()
            return
        if isinstance(patch, _TreeChange):
            branch = patch.branch
            if patch.present:
                self.original.update(branch.original)
                self.state.update(branch.state)
                branch.original.clear()
                branch.state.clear()
            else:
                for path in list(self.original):
                    if _within(path, branch.path):
                        branch.original[path] = self.original.pop(path)
                        if path in self.state:
                            branch.state[path] = self.state.pop(path)
            self._generation = patch.generation
            self.revision += 1
            self._compare_saved()
            return
        for path, value in patch.items():
            original = self.original[path]
            if not value.shares_track(self.current(path)):
                self.track_revision += 1
            if value == original:
                self.state.pop(path, None)
            else:
                self.state[path] = value
            if value == self.saved.get(path, original):
                self.modified.discard(path)
            else:
                self.modified.add(path)
        self.revision += 1
        self.dirty = self.deleted or bool(self.modified)

    @EditHistory.saved.setter
    def saved(self, snapshot):
        self.mark_saved(snapshot, self.structural_revision)

    def mark_saved(self, snapshot, structural_revision):
        """Compare against the captured paths even if editing continued during Save."""
        self._saved = snapshot.copy()
        self._saved_structure = structural_revision
        self._compare_saved()

    def _compare_saved(self):
        self.modified = {
            path for path in self.state.keys() | self.saved.keys()
            if self.state.get(path) != self.saved.get(path)
        }
        self.deleted = self._saved_structure != self.structural_revision
        self.dirty = self.deleted or bool(self.modified)

    def remove(self, root):
        # A direct API removal bypasses the editor and destroys the native prim.
        self._invalidate(set(), {root})

    def external_change(self, paths):
        """Keep unrelated undo entries when native edits replace tracked values."""
        if paths.isdisjoint(self.original):
            self.structural_change()
            return
        self._invalidate(paths)

    def _invalidate(self, paths, roots=frozenset()):
        def affected(path):
            return path in paths or any(_within(path, root) for root in roots)

        removed = {path for path in self.original if affected(path)}
        for path in removed:
            self.original.pop(path)
            self.state.pop(path, None)
            self.saved.pop(path, None)
        self.modified.difference_update(removed)
        self.structural_change()
        if self.past:
            kept = deque()
            for entry in reversed(self.past):
                if isinstance(entry.before, _Move):
                    move = entry.before
                    # A replaced branch or missing parent prevents this move.
                    # Prune dependent entries on both sides, keeping unrelated edits.
                    if affected(move.source) or affected(move.destination):
                        roots = roots | {move.source, move.destination}
                        continue
                    # Older entries address descendants at their previous paths.
                    paths = {move.remap(path) for path in paths}
                    roots = {move.remap(root) for root in roots}
                    kept.appendleft(entry)
                    continue
                if isinstance(entry.before, _TreeChange):
                    path = entry.before.branch.path
                    if not any(_within(path, root) or _within(root, path) for root in roots):
                        kept.appendleft(entry)
                    continue
                # A prior object with the same path may now be in a detached branch.
                before = {path: value for path, value in entry.before.items() if not affected(path)}
                if len(before) == len(entry.before):
                    kept.appendleft(entry)
                    continue
                if before:
                    after = {path: entry.after[path] for path in before}
                    if isinstance(entry.before, _KeyRemoval):
                        before = _KeyRemoval(before, entry.before.frame)
                    kept.appendleft(replace(entry, before=before, after=after, size=self._entry_size(before, after)))
            self.past = kept
            self._size = sum(entry.size + getsizeof(entry) for entry in self.past)

    def structural_change(self):
        self._clear_redo()
        self._external += 1
        self.revision += 1
        self.deleted = self.dirty = True


class SceneEdits:
    """Commit native previews and any linked USD opinions in one scene history."""

    def __init__(self, editor):
        self.editor = editor
        self.history = SceneHistory()
        self.gesture = None
        self._pending_key = None
        self.cancelled = False
        self.unlinked_path = None
        self.timeline = SceneTimeline(self)
        editor._track_scene_edits()
        operations = {
            "loading.cancel": Command(
                "Cancel file load", dict(job_id="active load ID"), self._cancel_load, True, "cancel"
            ),
            "scene.set_local_transform": Command(
                "Transform", dict(path="absolute path", translation="optional local XYZ",
                                  rotation_wxyz="optional quaternion", scale="optional XYZ"),
                self._transform, True,
            ),
            "scene.set_state": Command(
                "Object state", dict(path="absolute path", active="bool?", visible="bool?"),
                self._state, True,
            ),
            "scene.seek": Command("Seek scene", dict(frame="zero-based int"), self.timeline.seek, True, "view"),
            "scene.insert_key": Command(
                "Insert transform key", dict(path="absolute path"), self._insert_key, True,
            ),
            "scene.move_keys": Command("Move transform keys", {}, self._edit_keys, kind="internal"),
            "scene.remove_keys": Command("Delete transform keys", {}, self._edit_keys, kind="internal"),
            "scene.auto_key": Command("Key transform", {}, self._replace, kind="internal"),
        }
        for kind, label in (("transform", "Transform"), ("state", "Object state"), ("tint", "Tint"),
                            ("lens", "Camera lens"), ("light", "Light emission"),
                            ("velocity", "Initial velocity"), ("colliders", "Collider dimensions")):
            operations["scene." + kind] = Command(label, {}, self._replace, kind="internal")
        self.doc = editor.commands.open(
            "Scene", self.history, operations, install=self._install, busy=lambda: self.gesture is not None,
            cancel=self.cancel, describe=self._describe, inspect=self._inspect, sync=self.collect,
        )

    def _cancel_load(self, origin, *, job_id):
        loading = self.editor.loading
        if not loading.job or loading.job["job_id"] != job_id:
            raise Rejected("NOT_FOUND", "This load is no longer active")
        loading.cancel()
        return dict(job_id=job_id)

    def removed(self, path):
        self.editor._accept_scene_edit(path)
        if self.gesture and (self.gesture[1] == path or self.gesture[1].startswith(path + "/")):
            self.gesture = None
        self.history.remove(path)
        self.doc.session.record(self.doc, "scene.remove", "removed", path=path)

    def change_tree(self, path, *, created):
        """Claim Add's completed subtree or detach a confirmed Scene deletion."""
        self.collect(added=path if created else None)
        branch = _Branch(path, self.editor._editor_subtree(path))
        if not created:
            self.editor._set_subtree_present(branch.native, False)
        label = ("Add " if created else "Delete ") + path
        entry = self.history.commit_tree(branch, created, label)
        self.doc.session.record(
            self.doc, "scene.add" if created else "scene.remove", "applied",
            path=path, label=label, transaction_id=entry.transaction_id,
        )

    def reparent(self, path, parent):
        self.editor.files.check_idle()
        self.collect()
        self._read(path)
        destination, old_index = self.editor._reparent_prim(path, parent)
        label = f"Move {path} to {parent}"
        entry = self.history.commit_move(
            path, destination, old_index, self.editor._editor_prim(destination), label
        )
        self.doc.session.record(
            self.doc, "scene.reparent", "applied", path=path, parent=parent,
            label=label, transaction_id=entry.transaction_id,
        )

    def collect(self, *, added=None):
        """Count native changes once, after the active gesture has claimed its path."""
        paths = self.editor._take_scene_edits()
        if added:
            paths = {path for path in paths if not _within(path, added)}
        if self.gesture:
            paths.discard(self.gesture[1])
        if not paths:
            return
        if self.editor._has_linked_stage:
            self.unlinked_path = min(paths)
        self.history.external_change(paths)
        self.doc.session.record(self.doc, "scene.change", "applied", paths=sorted(paths))

    def _read(self, path):
        if path not in self.history.original:
            self.history.original[path] = self.editor._editor_prim(path)
        return self.history.current(path)

    def _replace(self, patch, *, path, value):
        previous = self._read(path)
        if self.editor._has_linked_stage:
            value = self.editor._prepare_usd_edit(path, previous, value)
        if value == previous:
            patch.pop(path, None)
        else:
            patch[path] = value
        return patch

    def _state(self, state, *, path, visible=None, active=None):
        if any(v is not None and type(v) is not bool for v in (visible, active)):
            raise ValueError("Expected boolean state")
        old = state.get(path, self._read(path))
        new = old.with_state(old.active if active is None else active,
                             old.visible if visible is None else visible)
        return self._replace(state, path=path, value=new)

    def _transform(self, state, *, path, translation=None, rotation_wxyz=None, scale=None):
        if translation is None and rotation_wxyz is None and scale is None:
            raise ValueError("Supply at least one transform field")
        prim = _resolve_prim(self.editor, path)
        _static_ancestry(prim)
        if prim.get_children():
            raise Rejected("UNSUPPORTED", "Remote transforms require a leaf prim")
        old = state.get(path, self._read(path))
        if old.keyed:
            raise Rejected("UNSUPPORTED", f"{path} has transform keys. Move an unkeyed parent instead.")
        matrix = _update_transform(prim, old.local, translation, rotation_wxyz, scale)
        return self._replace(state, path=path, value=old.with_matrix(matrix))

    def _insert_key(self, patch, *, path):
        if self.editor._has_linked_stage:
            raise Rejected("UNSUPPORTED", "Linked USD animation is read-only.")
        if self.editor.active != "Viewer" or (
            self.editor.playback_controller.has_targets and not self.timeline.active
        ):
            raise Rejected("BUSY", "Return to the scene timeline before inserting a key.")
        prim = _resolve_prim(self.editor, path)
        _static_ancestry(prim)
        old = patch.get(path, self._read(path))
        value = old.with_key(self.editor.scene_frame, False)
        return self._replace(patch, path=path, value=value)

    def _edit_keys(self, patch, *, keys, delta=None):
        if self.editor._has_linked_stage:
            raise Rejected("UNSUPPORTED", "Linked USD animation is read-only.")
        frame, end = self.editor.scene_frame, self.editor.scene_end_frame
        for path, frames in keys.items():
            old = patch.get(path, self._read(path))
            value = old.edit_keys(frames, delta, frame, end)
            self._replace(patch, path=path, value=value)
        return _KeyRemoval(patch, frame) if delta is None and frame else patch

    def _values(self, item, frame=None):
        tint = item.tint
        # Both sides of a change are evaluated before the candidate is installed.
        local = item.local_at(self.editor.scene_frame if frame is None else frame)
        values = dict(local=np.asarray(local).tolist(), active=item.active, visible=item.visible,
                      policy=item.policy.name, tint=[tint.x, tint.y, tint.z, tint.w] if tint else None)
        if item.colliders:
            values["collider_sizes"] = item.colliders
        if item.initial_velocity is not None:
            linear, angular = item.initial_velocity
            values["initial_velocity"] = dict(
                linear_m_s=[linear.x, linear.y, linear.z],
                angular_rad_s=[angular.x, angular.y, angular.z],
            )
        if self.editor._has_linked_stage:
            lens, light = item.lens, item.emission
            if lens is not None:
                values["lens"] = dict(vertical_fov_degrees=lens.x, near_plane=lens.y, far_plane=lens.z)
            if light is not None:
                values["light"] = dict(color=[light.x, light.y, light.z], intensity=light.w)
        return values

    def _inspect(self, state, offset, limit):
        return {path: self._values(value)
                for path, value in islice(state.items(), offset, offset + limit)}

    def _describe(self, before, patch):
        if isinstance(patch, _Move):
            yield dict(path=patch.source, destination=patch.destination)
            return
        if isinstance(patch, _TreeChange):
            yield dict(path=patch.branch.path, present=patch.present)
            return
        frame = self._restore_frame(patch)
        for path, value in patch.items():
            yield dict(path=path, before=self._values(self.history.current(path)),
                       after=self._values(value, frame))

    def _restore_frame(self, patch):
        if isinstance(patch, _KeyRemoval) and not self.editor.scene_end_frame:
            return patch.frame

    def _install(self, patch):
        if isinstance(patch, _Move):
            parent = patch.destination.rpartition("/")[0] or "/"
            self.editor._reparent_prim(patch.source, parent, patch.index, patch.value)
            return
        if isinstance(patch, _TreeChange):
            self.editor._set_subtree_present(patch.branch.native, patch.present)
            return
        frame = self._restore_frame(patch)
        writes = []
        layer = []
        for path, value in patch.items():
            previous = self.history.current(path)
            # The live drag supplied this key. Only its track still needs installing.
            if value is self._pending_key:
                self._pending_key = None
                self.editor._apply_scene_key(path, value)
                self.editor._accept_scene_edit(path)
                continue
            current = self.editor._editor_prim(path)
            if self.editor._has_linked_stage:
                layer.append((path, previous, value))
            # A finished drag may already have its final pose in the native scene.
            if current.same_native(value):
                continue
            if current != previous:
                raise ValueError(f"{path} changed outside the editor")
            writes.append((path, previous, value))

        # The layer validates the batch and rolls back any partial authoring.
        restored = []
        try:
            for path, previous, value in writes:
                restored.append((path, previous))
                self.editor._restore_editor_prim(path, value)
            if layer:
                self.editor._apply_usd_edits(layer)
            if frame is not None:
                self.editor.set_scene_frame(frame)
        except Exception:
            for path, previous in reversed(restored):
                self.editor._restore_editor_prim(path, previous)
            raise
        finally:
            for path, _ in restored:
                self.editor._accept_scene_edit(path)
        if any(previous.keyed != value.keyed for _, previous, value in writes):
            self.timeline.attach()

    def begin(self, kind, path):
        if self.cancelled:
            return False
        if self.gesture is None:
            self.editor._check_document_change()
            self.collect()
            if self.editor._has_linked_stage and kind not in ("transform", "state", "lens", "light"):
                return False
            if not self.editor._can_edit_scene_prim(path, kind == "transform"):
                return False
            if self.timeline.active:
                self.timeline.panel.set_playing(False)
                if self.timeline.auto_key and kind == "transform":
                    _static_ancestry(self.editor.scene.get_prim_at_path(path))
                    self.timeline.error = ""
            self._read(path)
            self.gesture = kind, path
        return self.gesture == (kind, path)

    def finish(self):
        self.cancelled = False
        if self.gesture is None:
            return
        kind, path = self.gesture
        value = self.editor._editor_prim(path)
        self.editor._accept_scene_edit(path)
        self.gesture = None
        try:
            if kind == "transform" and self.timeline.auto_key:
                value = value.with_key(self.editor.scene_frame, True)
                self._pending_key = value
                kind = "auto_key"
            result = self.doc.ui("scene." + kind, path=path, value=value)
            if result["status"] == "unchanged" and (self.editor._has_linked_stage or kind == "auto_key"):
                # A drag back to the starting pose can still replace the op stack.
                self._restore_preview(path)
        except ValueError as error:
            if self.timeline.auto_key:
                self.timeline.error = str(error)
            self._restore_preview(path)
            raise
        finally:
            self._pending_key = None

    def _restore_preview(self, path):
        self.editor._restore_editor_prim(path, self.history.current(path))
        self.editor._accept_scene_edit(path)

    def cancel(self):
        _, path = self.gesture
        self.gesture = None
        self.cancelled = True
        self._restore_preview(path)
