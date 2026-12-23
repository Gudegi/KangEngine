"""Keep a sparse set of edited prim paths, including their authored local operations."""

from collections import deque
from dataclasses import replace
from itertools import islice
from sys import getsizeof

import numpy as np

from kangengine._edit_history import EditHistory
from kangengine.app.mcp.authoring import _static_ancestry, _update_transform
from kangengine.app.mcp.inspection import _resolve_prim

from ..commands import Command, Rejected


class SceneHistory(EditHistory):
    """Keep the current scene index in memory and store only changed paths per entry."""

    def __init__(self):
        super().__init__({}, measure=self._patch_size)
        self._saved = {}
        self.original = {}
        self.modified = set()
        self.deleted = False

    @staticmethod
    def _patch_size(patch):
        # Both sides of a patch own a path index.
        return 2 * getsizeof(patch) + sum(map(getsizeof, patch.values()))

    def begin(self):
        return {}

    def changed(self, patch):
        return bool(patch)

    def current(self, path):
        return self.state.get(path, self.original[path])

    def commit(self, patch, label, origin):
        before = {path: self.current(path) for path in patch}
        return self._push(before, patch, label, origin)

    def _advance(self, patch):
        for path, value in patch.items():
            original = self.original[path]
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
        self._saved = snapshot.copy()
        self.modified.clear()
        self.deleted = self.dirty = False

    def remove(self, root):
        # Deletion is irreversible. Keep surviving paths in multi-object edits.
        prefix = root + "/"
        removed = {path for path in self.original if path == root or path.startswith(prefix)}
        for path in removed:
            self.original.pop(path)
            self.state.pop(path, None)
            self.saved.pop(path, None)
        self.modified.difference_update(removed)
        self.future.clear()
        if removed:
            kept = deque()
            for entry in self.past:
                if removed.isdisjoint(entry.before):
                    kept.append(entry)
                    continue
                before = {path: value for path, value in entry.before.items() if path not in removed}
                if before:
                    after = {path: entry.after[path] for path in before}
                    kept.append(replace(entry, before=before, after=after, size=self._patch_size(before)))
            self.past = kept
        self._size = sum(entry.size + getsizeof(entry) for entry in self.past)
        self.revision += 1
        self.deleted = self.dirty = True


class SceneEdits:
    def __init__(self, editor):
        self.editor = editor
        self.history = SceneHistory()
        self.gesture = None
        self.cancelled = False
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
        }
        for kind, label in (("transform", "Transform"), ("state", "Object state"), ("tint", "Tint")):
            operations["scene." + kind] = Command(label, {}, self._replace, kind="internal")
        self.doc = editor.commands.open(
            "Scene", self.history, operations, install=self._install, busy=lambda: self.gesture is not None,
            cancel=self.cancel, describe=self._describe, inspect=self._inspect,
        )

    def _cancel_load(self, origin, *, job_id):
        loading = self.editor.loading
        if not loading.job or loading.job["job_id"] != job_id:
            raise Rejected("NOT_FOUND", "This load is no longer active")
        loading.cancel()
        return dict(job_id=job_id)

    def removed(self, path):
        if self.gesture and (self.gesture[1] == path or self.gesture[1].startswith(path + "/")):
            self.gesture = None
        self.history.remove(path)
        self.doc.session.record(self.doc, "scene.remove", "removed", path=path)

    def _read(self, path):
        if path not in self.history.original:
            self.history.original[path] = self.editor._editor_prim(path)
        return self.history.current(path)

    def _replace(self, patch, *, path, value):
        if value == self._read(path):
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
        matrix = _update_transform(old.local, translation, rotation_wxyz, scale)
        return self._replace(state, path=path, value=old.with_matrix(matrix))

    @staticmethod
    def _values(item):
        tint = item.tint
        return dict(local=np.asarray(item.local).tolist(), active=item.active, visible=item.visible,
                    policy=item.policy.name, tint=[tint.x, tint.y, tint.z, tint.w] if tint else None)

    def _inspect(self, state, offset, limit):
        return {path: self._values(value)
                for path, value in islice(state.items(), offset, offset + limit)}

    def _describe(self, before, patch):
        for path, value in patch.items():
            yield dict(path=path, before=self._values(self.history.current(path)), after=self._values(value))

    def _install(self, patch):
        # Check all targets before any write. The inspector already applied its preview.
        writes = []
        for path, value in patch.items():
            current = self.editor._editor_prim(path)
            if current == value:
                continue
            if current != self.history.current(path):
                raise ValueError(f"{path} changed outside the editor")
            writes.append((path, value))
        for path, value in writes:
            self.editor._restore_editor_prim(path, value)

    def begin(self, kind, path):
        if self.cancelled:
            return False
        if self.gesture is None:
            self.editor._check_document_change()
            self._read(path)
            self.gesture = kind, path
        return self.gesture == (kind, path)

    def finish(self):
        self.cancelled = False
        if self.gesture is None:
            return
        kind, path = self.gesture
        value = self.editor._editor_prim(path)
        self.gesture = None
        try:
            self.doc.ui("scene." + kind, path=path, value=value)
        except ValueError:
            self.editor._restore_editor_prim(path, self.history.current(path))
            raise

    def cancel(self):
        _, path = self.gesture
        self.gesture = None
        self.cancelled = True
        self.editor._restore_editor_prim(path, self.history.current(path))
