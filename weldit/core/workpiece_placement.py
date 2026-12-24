"""Placement and conservative footprint checks for simulated workpieces."""
from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def _stable_support_rotation(mesh: trimesh.Trimesh) -> np.ndarray:
    """Find a convex-hull support face whose projected center of mass is stable."""
    hull = mesh.convex_hull
    center_part = np.asarray(mesh.center_mass, float)
    vertices = np.asarray(hull.vertices, float)
    candidates = {}
    for face, normal in zip(hull.faces, hull.face_normals):
        normal = np.asarray(normal, float)
        plane_offset = float(np.dot(normal, hull.vertices[face[0]]))
        key = tuple(np.round(np.r_[normal, plane_offset], 5))
        candidates[key] = (normal, plane_offset)

    valid = []
    for normal, plane_offset in candidates.values():
        support_vertices = vertices[np.abs(vertices @ normal - plane_offset) <= 1e-5]
        if len(support_vertices) < 3:
            continue
        rotation, _ = Rotation.align_vectors(np.array([[0.0, 0.0, -1.0]]), normal[None, :])
        projected_support = rotation.apply(support_vertices)[:, :2]
        try:
            footprint = ConvexHull(projected_support)
        except Exception:
            continue
        center_world = rotation.apply(center_part)[:2]
        if np.any(footprint.equations[:, :2] @ center_world + footprint.equations[:, 2] > 1e-7):
            continue
        valid.append((float(footprint.volume), rotation.as_matrix()))
    if not valid:
        raise ValueError("Mesh has no stable support face with its center of mass inside")
    valid.sort(key=lambda item: item[0], reverse=True)
    return valid[0][1]


def workpiece_pose(mesh: trimesh.Trimesh, x_world_m: float, y_world_m: float,
                   yaw_deg: float, table_height_m: float,
                   stable_resting_pose: bool = True) -> np.ndarray:
    """Build a world pose at a table XY location, with the mesh bottom on top."""
    R_stable = _stable_support_rotation(mesh) if stable_resting_pose else np.eye(3)
    R_yaw = Rotation.from_euler("z", float(yaw_deg), degrees=True).as_matrix()
    R_world_part = R_yaw @ R_stable
    vertices_world_untranslated = np.asarray(mesh.vertices, float) @ R_world_part.T
    z_min = float(vertices_world_untranslated[:, 2].min())
    T_world_part = np.eye(4)
    T_world_part[:3, :3] = R_world_part
    T_world_part[:3, 3] = [float(x_world_m), float(y_world_m), float(table_height_m) - z_min]
    return T_world_part


def world_mesh_bounds(mesh: trimesh.Trimesh, T_world_part: np.ndarray) -> np.ndarray:
    vertices_world = np.asarray(mesh.vertices, float) @ np.asarray(T_world_part, float)[:3, :3].T
    vertices_world += np.asarray(T_world_part, float)[:3, 3]
    return np.vstack((vertices_world.min(axis=0), vertices_world.max(axis=0)))


def validate_workpiece_placement(mesh: trimesh.Trimesh, T_world_part: np.ndarray,
                                 usable_zone: dict, table_height_m: float,
                                 other_bounds: list[np.ndarray],
                                 clearance_m: float = 0.01) -> np.ndarray:
    """Reject poses outside the usable footprint, above/below the table, or overlapping.

    Pairwise axis-aligned footprint checks are conservative for rotated/concave CAD:
    they cannot admit an overlap, though they can reject interlocking bounding boxes.
    """
    bounds_world = world_mesh_bounds(mesh, T_world_part)
    for axis in ("x", "y"):
        low, high = map(float, usable_zone[axis])
        if bounds_world[0, "xyz".index(axis)] < low - 1e-9 or bounds_world[1, "xyz".index(axis)] > high + 1e-9:
            raise ValueError(f"Workpiece footprint is outside the usable {axis.upper()} zone")
    if abs(float(bounds_world[0, 2]) - float(table_height_m)) > 0.0005:
        raise ValueError("Workpiece must rest with its lowest point on the table surface")
    for other in other_bounds:
        overlap_x = min(bounds_world[1, 0], other[1, 0]) - max(bounds_world[0, 0], other[0, 0])
        overlap_y = min(bounds_world[1, 1], other[1, 1]) - max(bounds_world[0, 1], other[0, 1])
        overlap_z = min(bounds_world[1, 2], other[1, 2]) - max(bounds_world[0, 2], other[0, 2])
        if overlap_x > -clearance_m and overlap_y > -clearance_m and overlap_z > -clearance_m:
            raise ValueError("Workpiece overlaps or is too close to another workpiece")
    return bounds_world
