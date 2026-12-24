from pathlib import Path

import numpy as np
import pytest
import trimesh

from weldit.core.workpiece_placement import (
    validate_workpiece_placement, workpiece_pose, world_mesh_bounds,
)


ROOT = Path(__file__).resolve().parents[1]


def _fixture():
    mesh = trimesh.load(ROOT / "assets" / "parts" / "t_joint.stl",
                        force="mesh", process=False)
    zone = {"x": (-0.7, -0.3), "y": (-0.15, 0.15), "z": (0.75, 0.75)}
    return mesh, zone


def test_workpiece_pose_rests_on_table_and_placement_rejects_overlap_and_outside():
    mesh, zone = _fixture()
    T_first = workpiece_pose(mesh, -0.5, 0.0, 0.0, 0.75, stable_resting_pose=False)
    first_bounds = validate_workpiece_placement(mesh, T_first, zone, 0.75, [], 0.035)
    assert first_bounds[0, 2] == pytest.approx(0.75, abs=1e-7)
    with pytest.raises(ValueError, match="overlaps"):
        validate_workpiece_placement(mesh, T_first, zone, 0.75, [first_bounds], 0.035)
    T_clear = T_first.copy()
    T_clear[1, 3] += 0.08
    validate_workpiece_placement(mesh, T_clear, zone, 0.75, [first_bounds], 0.035)
    T_outside = T_first.copy()
    T_outside[0, 3] = -0.2
    with pytest.raises(ValueError, match="outside"):
        validate_workpiece_placement(mesh, T_outside, zone, 0.75, [], 0.035)


def test_stable_resting_option_places_supported_mesh_on_table():
    mesh, _ = _fixture()
    T_world_part = workpiece_pose(mesh, -0.5, 0.0, 23.0, 0.75,
                                  stable_resting_pose=True)
    bounds = world_mesh_bounds(mesh, T_world_part)
    assert bounds[0, 2] == pytest.approx(0.75, abs=1e-7)
    assert np.allclose(T_world_part[:3, :3].T @ T_world_part[:3, :3], np.eye(3), atol=1e-8)
