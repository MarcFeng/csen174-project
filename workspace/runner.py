"""Generation jobs: render every sample of a run and save it, reporting progress as it goes.

In the app each run gets its own background thread, so the page stays responsive
and you can leave and come back. Tests use background=False to run inline.

`make_renderer(config)` builds the generator for a run (generator.Generator in the
app). Anything works if it has render(index) -> RenderedSample; optional extras are
`starting_message` (shown before the first sample), `on_progress` (set here: the
renderer calls it with messages while it prepares, e.g. while making textures),
stop() (called on Cancel), close() and log_tail() (shown when generation fails).
"""

import threading
import time

from workspace.models import Sample

SLOW_SECONDS = 0.5  # show time per image and time left only when images take at least this long


class JobRunner:
    def __init__(self, store, make_renderer, background: bool = True):
        self.store = store
        self.background = background
        self.make_renderer = make_renderer
        self._cancel_flags: dict[str, threading.Event] = {}
        self._renderers: dict[str, object] = {}

    def start(self, run_id: str) -> None:
        self._cancel_flags[run_id] = threading.Event()
        if self.background:
            threading.Thread(target=self.generate, args=(run_id,), daemon=True, name=f"run-{run_id}").start()
        else:
            self.generate(run_id)

    def cancel(self, run_id: str) -> None:
        if run_id in self._cancel_flags:
            self._cancel_flags[run_id].set()
            renderer = self._renderers.get(run_id)
            if hasattr(renderer, "stop"):
                renderer.stop()

    def generate(self, run_id: str) -> None:
        run = self.store.get_run(run_id)
        config = run["config"]
        cancel = self._cancel_flags.setdefault(run_id, threading.Event())
        renderer = None
        try:
            renderer = self._renderers[run_id] = self.make_renderer(config)
            if getattr(renderer, "starting_message", None):
                self.store.set_progress(run_id, 0, renderer.starting_message)
            if hasattr(renderer, "on_progress"):
                renderer.on_progress = lambda message: self.store.set_progress(run_id, 0, message)
            first_done = None  # when sample 0 finished: timing starts there, so start-up isn't counted
            for index in range(config.samples):
                if cancel.is_set():
                    self.store.set_status(run_id, "cancelled", f"Cancelled after {index} of {config.samples} samples.")
                    return
                try:
                    rendered = renderer.render(index)
                except Exception:
                    if cancel.is_set():  # Cancel stopped the renderer mid-sample
                        self.store.set_status(run_id, "cancelled", f"Cancelled after {index} of {config.samples} samples.")
                        return
                    raise
                sample = Sample(f"sample_{index:04d}", index, config.image_width, config.image_height,
                                rendered.boxes, rendered.params, rendered.meta)
                self.store.save_sample(run_id, sample, rendered.png)
                now = time.monotonic()
                first_done = first_done or now
                self.store.set_progress(run_id, index + 1, _pace(index, config.samples, now - first_done))
            self.store.set_status(run_id, "review")
        except Exception as error:  # report it on the run page instead of losing it in a thread
            detail = renderer.log_tail() if hasattr(renderer, "log_tail") else ""
            message = f"Generation failed: {error}"
            if detail and detail not in message:
                message += f"\n{detail}"
            self.store.set_status(run_id, "failed", message)
            raise
        finally:
            self._cancel_flags.pop(run_id, None)
            self._renderers.pop(run_id, None)
            if hasattr(renderer, "close"):
                renderer.close()


def _pace(index: int, total: int, elapsed: float) -> str:
    """'2.9 s per image · about 4 min left', once there is a timing to go on and images are slow enough to care."""
    if index == 0:
        return ""
    per_image = elapsed / index
    if per_image < SLOW_SECONDS:
        return ""
    return f"{per_image:.1f} s per image · {describe_duration(per_image * (total - index - 1))} left"


def describe_duration(seconds: float) -> str:
    if seconds < 60:
        return "under a minute" if seconds >= 10 else "a few seconds"
    minutes = round(seconds / 60)
    if minutes < 90:
        return f"about {minutes} min"
    return f"about {seconds / 3600:.1f} hours"
