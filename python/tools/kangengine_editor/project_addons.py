"""Keep optional tool records independent of project and preview lifetimes."""

from dataclasses import dataclass
import json
from typing import Callable

from kangengine._edit_history import EditHistory

from .project_io import finite_number


@dataclass(frozen=True)
class ProjectCodec:
    """Describe one tool's versioned JSON entry, owned by the enabled add-on."""

    entry: str
    version: int
    encode: Callable
    decode: Callable
    remote_save: bool

    def __post_init__(self):
        if type(self.version) is not int or self.version < 1:
            raise ValueError("Project data needs a positive integer version")
        if not callable(self.encode) or not callable(self.decode):
            raise TypeError("Project data needs encode and decode callbacks")

    def read(self, raw):
        record = json.loads(
            raw.decode("utf-8"), parse_float=finite_number, parse_constant=finite_number
        )
        if not isinstance(record, dict) or record.keys() != {"version", "data"}:
            raise ValueError("Expected a version and data")
        version = record["version"]
        if type(version) is not int or version < 1:
            raise ValueError("Invalid record version")
        if version > self.version:
            raise ValueError(f"Version {version} requires a newer add-on")
        return self.decode(version, record["data"])

    def write(self, state):
        data = self.encode(state)
        return json.dumps(
            {"version": self.version, "data": data},
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")


@dataclass(frozen=True)
class _Binding:
    codec: ProjectCodec
    history: EditHistory


class ProjectAddons:
    """Keep original bytes until an edited record is successfully published."""

    def __init__(self):
        self.records: dict[str, bytes] = {}
        self.unavailable: dict[str, str] = {}
        self._decoded = {}
        self.bound: dict[str, _Binding] = {}
        self._revision = 0

    @property
    def revision(self):
        return self._revision + sum(
            item.history.revision for item in self.bound.values()
        )

    @property
    def dirty(self):
        return any(item.history.dirty for item in self.bound.values())

    @property
    def blocks_remote_save(self):
        return any(
            item.history.dirty
            and (
                item.codec.remote_save is not True
                or item.codec.entry in self.unavailable
            )
            for item in self.bound.values()
        )

    def prepare(self, records, registry):
        """Decode enabled owners only. Never look up modules from project contents."""
        codecs = (
            {c.entry: c for c in registry.project_data.values()} if registry else {}
        )
        self.records = records
        for entry, raw in records.items():
            codec = codecs.get(entry)
            if not codec:
                self.unavailable[entry] = "No enabled add-on registered this record"
                continue
            try:
                self._decoded[entry] = codec.read(raw)
            except (Exception, SystemExit) as error:
                self.unavailable[entry] = str(error) or type(error).__name__

    def restore(self, codec, initial, prepare, install):
        """Create the preview lazily using the command's normal evaluation path."""
        if codec.entry not in self._decoded:
            return initial
        state = self._decoded[codec.entry]
        try:
            prepared = prepare(state) if prepare else state
            if install:
                install(prepared)
        except (Exception, SystemExit) as error:
            # Abort tool setup so the editor releases a partially installed preview.
            raise ValueError(f"Cannot restore {codec.entry}: {error}") from error
        return state

    def bind(self, codec, doc):
        self.bound[doc.name] = _Binding(codec, doc.history)

    def detach(self, name):
        item = self.bound.pop(name)
        # Keep the project revision monotonic even when a draft is discarded.
        self._revision += item.history.revision + int(item.history.dirty)

    def capture(self, omit):
        records = self.records.copy()
        states = {}
        if omit is not None:
            if omit not in self.unavailable:
                raise ValueError("Only unavailable project records can be removed")
            del records[omit]

        # A clean or unopened tool must not migrate or rewrite its saved bytes.
        for item in self.bound.values():
            if not item.history.dirty:
                continue
            entry = item.codec.entry
            if entry in self.unavailable and entry != omit:
                raise ValueError(
                    f"{entry} is preserved. Resolve it in Settings > Add-ons before saving."
                )
            state = item.history.state
            try:
                records[entry] = item.codec.write(state)
            except (Exception, SystemExit) as error:
                raise ValueError(f"Cannot save {entry}: {error}") from error
            states[entry] = state
        return records, states

    def mark_saved(self, snapshot):
        """Commit captured bytes and state only after atomic replacement."""
        self.records = snapshot.addons.copy()
        for entry in tuple(self.unavailable):
            if entry not in self.records or entry in snapshot.addon_states:
                del self.unavailable[entry]
                self._revision += 1
        # A tool reopened during the write may still display the previous record.
        self._decoded.update(snapshot.addon_states)
        for item in self.bound.values():
            if item.codec.entry in snapshot.addon_states:
                item.history.saved = snapshot.addon_states[item.codec.entry]
