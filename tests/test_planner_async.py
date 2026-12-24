from threading import Event, get_ident
import time

from weldit.sim.planner import PlanResult, _trajectory_sample_times, plan_seam
from weldit.sim.planner_async import PlanExecutor


def test_trajectory_times_avoid_tiny_exact_multiple_tail_and_keep_short_tail():
    exact = _trajectory_sample_times(6.000000000000001, 0.02)
    intervals = exact[1:] - exact[:-1]
    assert exact[-1] == 6.000000000000001
    assert intervals.min() > 0.019999
    short = _trajectory_sample_times(6.013, 0.02)
    assert abs(short[-1] - 6.013) < 1e-12
    assert abs((short[-1] - short[-2]) - 0.013) < 1e-10


def test_plan_executor_reports_worker_progress_and_cooperatively_cancels():
    started = Event()
    progress = []
    caller_thread = get_ident()
    worker_thread = []

    def slow_planner(model, seam, pose, weld, planner, *, progress_callback, cancel_event):
        worker_thread.append(get_ident())
        progress_callback({"phase": "test", "completed": 0, "total": 1})
        started.set()
        cancel_event.wait(timeout=2)
        if cancel_event.is_set():
            return PlanResult(False, "cancelled", None, [])
        return PlanResult(True, None, None, [])

    with PlanExecutor(max_workers=1, planner_fn=slow_planner) as executor:
        job = executor.submit(None, None, None, {}, {}, progress.append)
        assert started.wait(timeout=1)
        job.cancel()
        result = job.result(timeout=2)

    assert result.reason == "cancelled"
    assert progress == [{"phase": "test", "completed": 0, "total": 1}]
    assert worker_thread and worker_thread[0] != caller_thread


def test_plan_seam_returns_cancelled_before_accessing_model_or_seam():
    cancel = Event()
    cancel.set()
    result = plan_seam(None, None, None, {}, {}, cancel_event=cancel)
    assert not result.success
    assert result.reason == "cancelled"
