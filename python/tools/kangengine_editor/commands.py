"""Route owner-thread edits through one history per open document."""

from collections import OrderedDict, deque
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
from itertools import islice
import logging
import time
from threading import get_ident
from uuid import uuid4

from kangengine._edit_history import EditHistory
from kangengine.app.capture import AutomationError

_LOG = logging.getLogger(__name__)
_EVENT_LIMIT = 512
_REQUEST_LIMIT = 256
_REQUEST_ID_LIMIT = 128
_CHANGE_LIMIT = 32
_ARGUMENT_LIMIT = 4096
_NAVIGATION = {"history.undo": "Undo", "history.redo": "Redo"}
_ACTION_STATUS = {"view": "displayed", "export": "exported", "cancel": "cancelled"}


@dataclass(frozen=True)
class Command:
    label: str
    schema: dict
    apply: Callable
    remote: bool = False
    kind: str = "edit"


class Rejected(ValueError):
    def __init__(self, code, reason):
        super().__init__(reason)
        self.code = code


class Document:
    """Prepare candidates without side effects, then install a successful evaluation."""

    def __init__(self, name, history, commands, *, prepare=None, install=None,
                 busy=None, cancel=None, describe=None, inspect=None, sync=None):
        self.name = name
        self.id = uuid4().hex
        self.history = history
        self.commands = commands
        self.prepare = prepare
        self.install = install
        self.busy = busy
        self.cancel = cancel
        self.describe = describe
        self.inspect = inspect
        self.sync = sync
        self.session = None

    @property
    def exposed(self):
        return any(op.remote for op in self.commands.values())

    @property
    def remote_history(self):
        # A document with local-only add-on edits cannot expose global navigation.
        return all(op.remote or op.kind == "internal" for op in self.commands.values())

    @property
    def preview(self):
        return bool(self.busy and self.busy())

    def info(self):
        h = self.history
        navigation = self.remote_history
        return dict(document_id=self.id, name=self.name, revision=h.revision,
                    dirty=h.dirty, preview=self.preview,
                    undo=h.past[-1].summary() if navigation and h.past else None,
                    redo=h.future[-1].summary() if navigation and h.future else None)

    def ui(self, command, **args):
        result = self.session.execute(self.id, command, args, origin="ui")
        if "code" in result:
            raise ValueError(result["reason"])
        return result

    def saved(self):
        self.history.saved = self.history.state
        self.session.record(self, "file.save", "saved")

    def cancel_preview(self):
        if self.preview and self.cancel:
            self.cancel()
            self.session.record(self, "preview.cancel", "cancelled")
            return True
        return False


class Commands:
    def __init__(self, check_access=None):
        self._owner = get_ident()
        self.documents = {}
        self._events = deque(maxlen=_EVENT_LIMIT)
        self._requests = OrderedDict()
        self.jobs = OrderedDict()
        self._check_access = check_access
        self._listeners = []
        self._dispatching = False
        self._pending = deque()
        self._event_id = 0

    def open(self, name, state, commands, **options):
        history = state if isinstance(state, EditHistory) else EditHistory(state)
        return self.attach(Document(name, history, commands, **options))

    def attach(self, doc):
        """Transfer a prepared document without rebuilding its command bindings."""
        if doc.session is not None:
            doc.session.close(doc.name)
        self.close(doc.name)
        self.documents[doc.name] = doc
        doc.session = self
        self.record(doc, "file.open", "opened")
        return doc

    def close(self, name):
        doc = self.documents.pop(name, None)
        if doc:
            doc.cancel_preview()
            self.record(doc, "file.close", "closed")
            doc.session = None

    def lookup(self, document_id):
        return next((d for d in self.documents.values() if d.id == document_id), None)

    def subscribe(self, listener):
        self._listeners.append(listener)
        return lambda: self._listeners.remove(listener)

    def record(self, doc, command, status, *, origin="ui", **fields):
        self._event_id += 1
        event = dict(event_id=self._event_id, time=time.time(), command=command,
                     status=status, origin=origin, **fields)
        if doc:
            event.update(document_id=doc.id, revision=doc.history.revision, dirty=doc.history.dirty)
        # Local-only add-on handlers can supply private change details.
        exposed = bool(doc and doc.exposed and (doc.remote_history or origin == "mcp"))
        self._events.append((exposed, event))
        self._dispatching = True
        try:
            for listener in tuple(self._listeners):
                try:
                    listener(deepcopy(event))
                except Exception:
                    _LOG.exception("Editor change listener failed")
        finally:
            self._dispatching = False
        while self._pending:
            self.execute(**self._pending.popleft())
        return deepcopy(event)

    def changes(self, after=0, limit=50, *, remote=False):
        if not 1 <= limit <= _EVENT_LIMIT or after < 0:
            raise ValueError("Invalid event cursor or page size")
        matches = (e for exposed, e in self._events
                   if (exposed or not remote) and e["event_id"] > after)
        events = list(islice(matches, limit))
        gap = bool(self._events and after < self._events[0][1]["event_id"] - 1)
        cursor = events[-1]["event_id"] if len(events) == limit else self._event_id
        return dict(events=deepcopy(events), gap=gap, cursor=cursor, latest=self._event_id)

    def start_file_job(self, command, *, request_id=None, **fields):
        """Remote requests already emit an event through command dispatch."""
        if request_id:
            fields.update(origin="mcp", request_id=request_id)
        job = self.start_job(command, job_id=uuid4().hex, **fields)
        if not request_id:
            self.record(self.documents.get("Scene"), **job)
        return job

    def start_job(self, command, *, status="running", **fields):
        job = dict(command=command, status=status, **fields)
        self.jobs[job["job_id"]] = job
        if len(self.jobs) > _REQUEST_LIMIT:
            self.jobs.popitem(last=False)
        return job

    def job(self, doc, job_id, status, **details):
        # Finish the original request with its provenance and input range intact.
        job = self.jobs[job_id]
        job.update(status=status, **details)
        self.record(doc, **job)

    def query(self, command, *, document_id=None, offset=0, limit=50, after=0, job_id=None):
        if not 1 <= limit <= _EVENT_LIMIT or offset < 0:
            raise ValueError("Invalid page size or offset")
        if command == "editor_documents":
            return dict(documents=[doc.info() for doc in self.documents.values() if doc.exposed])
        if command == "editor_changes":
            return self.changes(after, limit, remote=True)
        if command == "editor_job":
            if job_id not in self.jobs:
                raise AutomationError("NOT_FOUND", "Unknown or expired job")
            return self.jobs[job_id].copy()
        doc = self.lookup(document_id)
        if not doc or not doc.exposed:
            raise AutomationError("STALE_DOCUMENT", "Document is closed or unavailable")
        result = doc.info()
        if command == "editor_history":
            if not doc.remote_history:
                raise AutomationError("UNAVAILABLE", "History contains local-only commands")
            for key, stack in (("past", doc.history.past), ("future", doc.history.future)):
                result[key] = [e.summary() for e in islice(reversed(stack), offset, offset + limit)]
                result[key + "_count"] = len(stack)
        elif command == "editor_commands":
            operations = {
                name: dict(label=op.label, args=op.schema, kind=op.kind)
                for name, op in doc.commands.items() if op.remote
            }
            editable = any(op["kind"] == "edit" for op in operations.values())
            if editable and doc.remote_history:
                for name, label in _NAVIGATION.items():
                    operations[name] = dict(label=label, args={}, kind="history")
            if editable:
                operations["history.batch"] = dict(
                    label="Batch edit", args={"commands": "array of {command, args}"}, kind="batch"
                )
            result["commands"] = operations
        elif command == "editor_inspect" and doc.inspect:
            result["state"] = doc.inspect(doc.history.state, offset, limit)
        return result

    def remote(self, session, request, caller="mcp", *, frame_id=None):
        # AutomationService serializes even simultaneous retries on the owner thread.
        request_id = request.get("request_id")
        key = (session, caller, request_id)
        if not isinstance(request_id, str) or not request_id or len(request_id) > _REQUEST_ID_LIMIT:
            raise ValueError(f"Expected a nonempty request_id up to {_REQUEST_ID_LIMIT} characters")
        if set(request) != {"request_id", "app_session_id", "document_id",
                           "expected_revision", "command", "args"}:
            raise ValueError("Expected session, document, request, revision, command and args")
        if type(request["expected_revision"]) is not int:
            raise ValueError("Expected an integer revision")
        if request["app_session_id"] != session:
            raise ValueError("Stale app session")
        payload = sha256(json.dumps(request, sort_keys=True, allow_nan=False).encode()).digest()
        if key in self._requests:
            previous, receipt = self._requests[key]
            if previous != payload:
                raise ValueError("Request ID already used for another command")
            return deepcopy(receipt)

        receipt = self.execute(request["document_id"], request["command"], request["args"],
                               expected_revision=request["expected_revision"], origin="mcp",
                               request_id=request_id)
        receipt["app_session_id"] = session
        if frame_id is not None:
            receipt["processed_before_frame_id"] = frame_id
        self._requests[key] = (payload, deepcopy(receipt))
        if len(self._requests) > _REQUEST_LIMIT:
            self._requests.popitem(last=False)
        return receipt

    def execute(self, document_id, command, args=None, *, expected_revision=None,
                origin="python", request_id=None):
        if get_ident() != self._owner:
            raise RuntimeError("Submit editor commands on the app thread")
        if self._dispatching:
            self._pending.append(dict(document_id=document_id, command=command, args=args,
                                      expected_revision=expected_revision, origin=origin,
                                      request_id=request_id))
            return {"status": "queued"}
        doc = self.lookup(document_id)
        fields = dict(document_id=document_id, request_id=request_id, origin=origin)
        status = "rejected"
        try:
            if doc is None or (origin == "mcp" and not doc.exposed):
                raise Rejected("STALE_DOCUMENT", "Document is closed")
            # Native edits can advance the revision and invalidate redo entries.
            if doc.sync:
                doc.sync()
            history = doc.history
            fields["previous_revision"] = history.revision
            if expected_revision is not None and expected_revision != history.revision:
                raise Rejected("REVISION_CONFLICT", "Reload the current document state")
            if self._check_access:
                try:
                    self._check_access()
                except RuntimeError as error:
                    raise Rejected("BUSY", str(error)) from error
            if doc.preview:
                raise Rejected("BUSY", "Apply or cancel the current preview first")
            args = {} if args is None else args
            if not isinstance(args, dict):
                raise ValueError("Expected an argument object")
            encoded = None
            if origin != "ui":
                encoded = json.dumps(args, allow_nan=False)
            status = self._apply(doc, command, args, origin, fields)
            # Only accepted commands have passed domain argument validation.
            if encoded and len(encoded) <= _ARGUMENT_LIMIT and doc.name in ("Viewer", "Edit", "Scene", "Angle", "IK"):
                fields["args"] = json.loads(encoded)
        except (Rejected, AutomationError) as error:
            fields.update(code=error.code, reason=str(error))
        except (ValueError, TypeError, KeyError, IndexError) as error:
            fields.update(code="INVALID_ARGUMENT", reason=str(error))
        except Exception as error:
            status = "failed"
            fields.update(code="EVALUATION_FAILED", reason=str(error))
        return self.record(doc, command, status, **fields)

    def _apply(self, doc, command, args, origin, fields):
        h = doc.history
        before = h.state
        entry = None
        if command in _NAVIGATION:
            if origin == "mcp" and not doc.remote_history:
                raise Rejected("UNAVAILABLE", "History contains local-only commands")
            if args:
                raise ValueError("History navigation takes no arguments")
            undo = command == "history.undo"
            stack = h.past if undo else h.future
            if not stack:
                return "unchanged"
            entry = stack[-1]
            candidate = entry.before if undo else entry.after
            label = f"{_NAVIGATION[command]} {entry.label}"
        else:
            batch = command == "history.batch"
            items = args["commands"] if batch else [dict(command=command, args=args)]
            if not isinstance(items, list) or not items:
                raise ValueError("Expected a nonempty command list")
            candidate = h.begin()
            label = "Batch edit"
            for idx, item in enumerate(items):
                if batch:
                    fields["item_index"] = idx
                if not isinstance(item, dict) or set(item) != {"command", "args"}:
                    raise ValueError("Expected command and args for each edit")
                name = item["command"]
                operation = doc.commands.get(name)
                if operation is None or (origin == "mcp" and not operation.remote):
                    raise Rejected("UNAVAILABLE", f"Command unavailable: {name}")
                if operation.kind == "internal" and origin != "ui":
                    raise Rejected("UNAVAILABLE", "Only the owning tool can commit previews")
                if batch and (operation.kind in _ACTION_STATUS or operation.kind in ("job", "file")):
                    raise ValueError("Only edits can run in a batch")
                if operation.kind == "file":
                    # ProjectFiles owns the job and emits its terminal event.
                    fields.update(operation.apply(origin, fields["request_id"], h.revision, item["args"]))
                    return "started"
                if operation.kind in _ACTION_STATUS:
                    # These actions leave the authored state and redo stack intact.
                    fields.update(operation.apply(origin, **item["args"]))
                    return _ACTION_STATUS[operation.kind]
                if operation.kind == "job":
                    fields.update(operation.apply(**item["args"]))
                    fields["input_revision"] = h.revision
                    completed = fields.get("reused", False)
                    self.start_job(name, status="completed" if completed else "running", **fields)
                    return "completed" if completed else "started"
                if not batch:
                    label = operation.label
                candidate = operation.apply(candidate, **item["args"])
            fields.pop("item_index", None)
            if not h.changed(candidate):
                return "unchanged"

        changes = list(islice(doc.describe(before, candidate), _CHANGE_LIMIT + 1)) if doc.describe else []
        fields["label"] = label
        try:
            prepared = doc.prepare(candidate) if doc.prepare else candidate
            if doc.install:
                doc.install(prepared)
        except Exception as error:
            fields.update(code="EVALUATION_FAILED", reason=str(error))
            return "failed"
        if entry is None:
            entry = h.commit(candidate, label, origin)
        elif undo:
            h.undo()
        else:
            h.redo()
        fields.update(transaction_id=entry.transaction_id, changes=changes[:_CHANGE_LIMIT],
                      truncated=len(changes) > _CHANGE_LIMIT)
        return "applied"
