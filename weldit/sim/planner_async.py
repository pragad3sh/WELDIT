"""Threaded planner job wrapper with cooperative progress and cancellation."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from threading import Event

from .planner import plan_seam, plan_seam_sequence


@dataclass
class PlanningJob:
    future: Future
    cancel_event: Event

    def cancel(self) -> bool:
        """Request cooperative cancellation; returns Future.cancel's result."""
        self.cancel_event.set()
        return self.future.cancel()

    def result(self, timeout: float | None = None):
        return self.future.result(timeout=timeout)

    @property
    def done(self) -> bool:
        return self.future.done()


class PlanExecutor:
    """Submit plans off-thread; progress callbacks execute on the worker thread.

    A Qt caller must forward progress to the GUI thread using its signal/slot
    mechanism. The planner and MuJoCo model remain owned by the caller.
    """
    def __init__(self, max_workers: int = 1, planner_fn=plan_seam):
        if int(max_workers) < 1:
            raise ValueError("max_workers must be positive")
        self._pool = ThreadPoolExecutor(max_workers=int(max_workers),
                                        thread_name_prefix="weldit-planner")
        self._planner_fn = planner_fn

    def submit(self, model, seam, T_world_part, weld_config, planner_config,
               progress_callback=None) -> PlanningJob:
        cancel_event = Event()
        future = self._pool.submit(
            self._planner_fn, model, seam, T_world_part, weld_config,
            planner_config, progress_callback=progress_callback,
            cancel_event=cancel_event,
        )
        return PlanningJob(future, cancel_event)

    def submit_sequence(self, model, seams_with_poses, weld_config, planner_config,
                        progress_callback=None,
                        orientation_offset_rpy_deg=(0.0,0.0,0.0)) -> PlanningJob:
        """Plan ordered seams and checked free-space transitions off-thread."""
        cancel_event = Event()
        future = self._pool.submit(
            plan_seam_sequence, model, seams_with_poses, weld_config,
            planner_config, progress_callback=progress_callback,
            cancel_event=cancel_event, orientation_offset_rpy_deg=orientation_offset_rpy_deg,
        )
        return PlanningJob(future, cancel_event)

    def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
        self._pool.shutdown(wait=wait, cancel_futures=cancel_futures)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.shutdown()
