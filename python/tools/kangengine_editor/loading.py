"""Advance cancellable preview loads during pre_render on the App thread."""

from concurrent.futures import Future

from kangengine import imgui, tasks


class Loading:
    """A new file request supersedes the previous one, including pending uploads."""

    def __init__(self, commands):
        self._commands = commands
        self._tasks = None
        self._steps = None
        self._task = None
        self.job = None
        self.error = ""

    @property
    def tasks(self):
        if self._tasks is None:
            self._tasks = tasks.BackgroundTasks()
        return self._tasks

    def start(self, label, steps, *, document=None, is_current=None):
        """Yield CPU tasks or texture batches. Install after the last yield."""
        self.cancel()
        self.error = ""
        self._label = label
        self._steps = steps
        self._document = document
        self._is_current = is_current
        self._revision = document.history.revision if document else None
        # File names and loader errors stay local, even for add-on requests.
        self.job = self._commands.start_file_job(
            "file.load", stage="queued", completed=0, total=0
        )
        job_id = self.job["job_id"]
        self._advance()
        return job_id

    def _finish(self, status):
        job_id = self.job["job_id"]
        self._steps = self._task = self._document = self._is_current = self.job = None
        self._commands.job(
            self._commands.documents.get("Scene"),
            job_id,
            status,
            stage=status,
            completed=0,
            total=0,
        )

    def cancel(self):
        if self._task is None:
            return False
        self._task.cancel()
        self._steps.close()
        self._finish("cancelled")
        return True

    def close(self):
        self.cancel()
        if self._tasks is not None:
            self._tasks.close()
            self._tasks = None

    def poll(self):
        if self.job is None:
            return
        doc = self._document
        if self._is_current is not None:
            stale = not self._is_current()
        else:
            stale = doc is not None and not doc.session
        if stale or (doc and (doc.preview or doc.history.revision != self._revision)):
            self.cancel()
            return
        self._advance()

    def _advance(self):
        task = self._task
        try:
            result = None
            try:
                if isinstance(task, tasks.TextureBatch):
                    if not task.advance():
                        self._progress()
                        return
                elif task is not None:
                    if not task.done():
                        self._progress()
                        return
                    result = task.result()
                    if result is None:
                        self.cancel()
                        return
            except (OSError, RuntimeError, ValueError) as error:
                # A linked skin may fail independently of the saved animation.
                self._task = None
                self._task = self._steps.throw(error)
            else:
                # Installing a result can itself switch tools.
                self._task = None
                self._task = self._steps.send(result)
            self._progress()
        except StopIteration:
            self._finish("completed")
        except Exception as error:
            self.error = str(error) or type(error).__name__
            self._finish("failed")

    def _progress(self):
        if isinstance(self._task, Future):
            self.job.update(stage="reading", completed=0, total=0)
            return
        stage, done, total = self._task.progress()
        self.job.update(stage=stage, completed=done, total=total)

    def draw(self):
        job = self.job
        if not job and not self.error:
            return
        stage = job["stage"].replace("_", " ").capitalize() if job else ""
        fraction = job["completed"] / job["total"] if job and job["total"] else -1
        if imgui._loading_status(self._label, stage or "Loading", fraction, self.error):
            self.cancel()
            self.error = ""
