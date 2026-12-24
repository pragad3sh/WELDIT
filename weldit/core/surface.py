"""Surface-distance helpers for design-frame weld paths."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

from .path import SeamPath
from .transforms import transform_points


def seam_surface_distances(mesh: trimesh.Trimesh | str | Path,
                           seam: SeamPath,
                           T_world_part: np.ndarray) -> np.ndarray:
    """Return each seam waypoint's distance to the instance mesh, in metres.

    Waypoints are transformed part→world and then back to the mesh frame before
    closest-triangle queries. The round trip makes the frame contract explicit;
    Euclidean distance is invariant under the rigid instance transform.
    ``closest_point_naive`` avoids trimesh's optional ``rtree`` dependency and is
    appropriate here because a seam has few waypoints.
    """
    mesh_part = (trimesh.load(Path(mesh), force="mesh", process=False)
                 if isinstance(mesh, (str, Path)) else mesh)
    if not isinstance(mesh_part, trimesh.Trimesh):
        raise TypeError("mesh must be a trimesh.Trimesh or a mesh path")
    T_world_part = np.asarray(T_world_part, dtype=float)
    if T_world_part.shape != (4, 4):
        raise ValueError("T_world_part must have shape (4, 4)")
    points_part = np.asarray([waypoint.p_part for waypoint in seam.waypoints], float)
    points_world = transform_points(T_world_part, points_part)
    T_part_world = np.linalg.inv(T_world_part)
    checked_points_part = transform_points(T_part_world, points_world)
    _, distances_m, _ = trimesh.proximity.closest_point_naive(mesh_part, checked_points_part)
    return np.asarray(distances_m, dtype=float)
