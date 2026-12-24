import json
from pathlib import Path

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from weldit.core.path import SeamPath
from weldit.core.surface import seam_surface_distances


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("design_name", ["t_joint", "l_bracket"])
def test_demo_seam_waypoints_are_on_mesh_surface_at_three_instance_poses(design_name):
    entries = json.loads((ROOT / "assets" / "paths" / "demo_seams.json").read_text(encoding="utf-8"))
    seam = SeamPath.from_dict(entries[design_name][0])
    mesh = trimesh.load(ROOT / "assets" / "parts" / f"{design_name}.stl",
                        force="mesh", process=False)
    poses = []
    for translation, rpy_deg in (
        ((-0.50, 0.00, 0.75), (0.0, 0.0, 0.0)),
        ((-0.42, 0.08, 0.75), (0.0, 0.0, 90.0)),
        ((-0.58, -0.08, 0.75), (0.0, 0.0, -37.0)),
    ):
        T_world_part = np.eye(4)
        T_world_part[:3, :3] = Rotation.from_euler("xyz", rpy_deg, degrees=True).as_matrix()
        T_world_part[:3, 3] = translation
        poses.append(T_world_part)

    for T_world_part in poses:
        distances_m = seam_surface_distances(mesh, seam, T_world_part)
        assert distances_m.shape == (len(seam.waypoints),)
        assert float(np.max(distances_m)) <= 0.0005
