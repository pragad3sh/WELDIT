import numpy as np
import yaml
import pytest

from scripts.eval_planner_a7 import run_arc_case, run_tall_case


def _config():
    with open("config/weldit.yaml", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


@pytest.mark.slow
def test_curved_arc_on_plate_plans_with_15_waypoints():
    cfg = _config()
    result = run_arc_case(cfg)
    assert result.success, result.reason
    assert len(result.waypoints) == 15
    assert max(w.ctwd_error_m for w in result.waypoints) < 0.0005
    assert max(abs(w.work_angle_error_rad) for w in result.waypoints) < np.deg2rad(0.1)
    assert max(abs(w.travel_angle_error_rad) for w in result.waypoints) < np.deg2rad(0.1)
    assert not any(w.collisions for w in result.waypoints)
    assert result.swept_samples > 0
    assert min(w.joint_margin_rad for w in result.waypoints) > 0
    assert min(w.manipulability for w in result.waypoints) > 0
    assert result.max_joint_jump_rad <= cfg["planner"]["max_joint_jump_rad"]
    assert result.computation_time_s < 5.0
    assert result.trajectory_max_speed_error_fraction <= 0.05
    assert result.trajectory_max_path_error_m <= cfg["planner"]["tcp_path_tolerance_m"]


@pytest.mark.slow
def test_40cm_tall_part_plans_with_two_10cm_gap_neighbors():
    cfg = _config()
    result, instance_ids = run_tall_case(cfg)
    assert set(instance_ids) == {"middle", "neighbor_left", "neighbor_right"}
    assert result.success, result.reason
    assert len(result.waypoints) == 15
    assert not any(w.collisions for w in result.waypoints)
    assert result.swept_samples > 0
    assert min(w.joint_margin_rad for w in result.waypoints) > 0
    assert min(w.manipulability for w in result.waypoints) > 0
    assert result.max_joint_jump_rad <= cfg["planner"]["max_joint_jump_rad"]
    assert result.trajectory_max_speed_error_fraction <= 0.05
