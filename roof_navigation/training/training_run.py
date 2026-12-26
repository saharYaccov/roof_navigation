"""Pace real environment actions independently of the Gradio render timer."""

from threading import Event, Lock, Thread
from time import monotonic

STEPS_PER_SECOND = 200_000
BATCH_STEPS = 100
MIN_BUDGET = 1000
MAX_BUDGET = 10_000_000_000_000


class TrainingRun:
    def __init__(self, budget):
        self.budget = budget
        self.completed = 0
        self.elapsed = 0.0
        self.error = None
        self.lock = Lock()
        self._stop = Event()
        self._thread = None

    def start(self, step, on_finish=None):
        self._thread = Thread(target=self._work, args=(step, on_finish), name="roof-training", daemon=True)
        self._thread.start()

    @property
    def active(self):
        return self._thread is not None and self._thread.is_alive()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def _work(self, step, on_finish):
        start = monotonic()
        try:
            while self.completed < self.budget and not self._stop.is_set():
                # Short batches keep camera snapshots and stop requests responsive.
                end = min(self.budget, self.completed + BATCH_STEPS)
                delay = start + end / STEPS_PER_SECOND - monotonic()
                if self._stop.wait(max(0.0, delay)):
                    break
                with self.lock:
                    while self.completed < end and not self._stop.is_set():
                        finished = step()
                        self.completed += 1
                        if finished:
                            self._stop.set()
                            break
                    self.elapsed = monotonic() - start
        except Exception as exc:
            with self.lock:
                self.error = str(exc)
        finally:
            with self.lock:
                self.elapsed = monotonic() - start
                if on_finish is not None:
                    on_finish(self)
