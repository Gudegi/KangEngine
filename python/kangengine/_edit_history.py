"""Track committed document states independently of viewport and playback state."""

from collections import deque
from dataclasses import dataclass
from sys import getsizeof
from uuid import uuid4

_HISTORY_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class Entry:
    before: object
    after: object
    label: str
    origin: str
    transaction_id: str
    size: int

    def summary(self):
        return dict(label=self.label, origin=self.origin, transaction_id=self.transaction_id)


class EditHistory:
    """Share immutable values across entries and retain the save point across pruning."""

    def __init__(self, state, *, measure=getsizeof, budget=_HISTORY_BYTES, content=None):
        self._content = content
        self.state = self._saved = state
        self.dirty = False
        self.revision = 0
        self.past = deque()
        self.future = []
        self._measure = measure
        self._budget = budget
        self._size = 0

    @property
    def saved(self):
        return self._saved

    @saved.setter
    def saved(self, snapshot):
        self._saved = snapshot
        self._update_dirty()

    def _update_dirty(self):
        if self._content:
            self.dirty = self._content(self.state) != self._content(self.saved)
        else:
            self.dirty = self.state != self.saved

    def _advance(self, state):
        self.state = state
        self.revision += 1
        self._update_dirty()

    def begin(self):
        return self.state

    def changed(self, candidate):
        return candidate != self.state

    def commit(self, state, label="Edit", origin="python"):
        if self.changed(state):
            return self._push(self.state, state, label, origin)

    def _clear_redo(self):
        self._size -= sum(item.size + getsizeof(item) for item in self.future)
        self.future.clear()

    def _entry_size(self, before, after):
        # Adjacent entries share their boundary state. Charge it only once.
        return self._measure(before)

    def _push(self, before, state, label, origin):
        cost = self._entry_size(before, state)
        entry = Entry(before, state, label, origin, uuid4().hex, cost)
        self._clear_redo()
        self.past.append(entry)
        self._size += cost + getsizeof(entry)
        while self._size > self._budget and len(self.past) > 1:
            self._size -= self.past.popleft().size + getsizeof(entry)
        self._advance(state)
        return entry

    def undo(self):
        if self.past:
            entry = self.past.pop()
            self.future.append(entry)
            self._advance(entry.before)

    def redo(self):
        if self.future:
            entry = self.future.pop()
            self.past.append(entry)
            self._advance(entry.after)
