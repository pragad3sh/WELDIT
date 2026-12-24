"""Deterministic geometric snap candidates for CAD-frame drawing."""
from __future__ import annotations

import numpy as np
import trimesh


SNAP_MODES = ("endpoint", "midpoint", "center", "quadrant", "intersection",
              "perpendicular", "nearest", "corner", "edge")


def _feature_edges(mesh, feature_angle_deg):
    """Boundary and sharp STL edges, excluding flat triangulation diagonals."""
    unique=np.asarray(mesh.edges_unique,dtype=int)
    counts=np.bincount(np.asarray(mesh.edges_unique_inverse,dtype=int),
                       minlength=len(unique))
    chosen=set(np.flatnonzero(counts==1).tolist())
    lookup={tuple(sorted(map(int,edge))):i for i,edge in enumerate(unique)}
    for edge,angle in zip(np.asarray(mesh.face_adjacency_edges,dtype=int),
                          np.asarray(mesh.face_adjacency_angles,float)):
        if float(angle)>=np.deg2rad(float(feature_angle_deg)):
            chosen.add(lookup[tuple(sorted(map(int,edge)))])
    return unique[np.asarray(sorted(chosen),dtype=int)] if chosen else np.empty((0,2),dtype=int)


def _segment_closest(point, start, end):
    direction = end-start
    denominator = float(np.dot(direction, direction))
    t = 0.0 if denominator < 1e-14 else float(np.clip(np.dot(point-start, direction)/denominator, 0, 1))
    return start+t*direction


def _segment_intersection_3d(a0, a1, b0, b1, tolerance):
    """Return the midpoint of two close segment projections, if they cross."""
    u, v, w = a1-a0, b1-b0, a0-b0
    aa, bb, cc = np.dot(u, u), np.dot(u, v), np.dot(v, v)
    dd, ee = np.dot(u, w), np.dot(v, w)
    den = aa*cc-bb*bb
    if abs(den) < 1e-14:
        return None
    s = float(np.clip((bb*ee-cc*dd)/den, 0, 1))
    t = float(np.clip((aa*ee-bb*dd)/den, 0, 1))
    pa, pb = a0+s*u, b0+t*v
    if np.linalg.norm(pa-pb) <= tolerance:
        return .5*(pa+pb)
    return None


def snap_point(mesh: trimesh.Trimesh, point_part, mode: str, paths=(),
               tolerance_m: float=0.008, reference_part=None,
               feature_angle_deg: float=25.0):
    """Snap a surface pick to geometry. Returns ``(point, label, distance)``.

    Endpoint/midpoint/intersection/perpendicular candidates come from existing
    paths. Center/quadrant are defined from the nearest planar face's projected
    vertex bounds, which keeps them useful on rectangular CAD faces. Nearest
    projects to the mesh, corner uses mesh vertices, and edge uses mesh edges.
    """
    mode = str(mode).lower()
    if mode not in SNAP_MODES:
        raise ValueError(f"unknown snap mode: {mode}")
    point = np.asarray(point_part, float).reshape(3)
    tolerance = float(tolerance_m)
    if tolerance < 0:
        raise ValueError("snap tolerance must be nonnegative")
    path_segments = []
    endpoints = []
    for path in paths:
        pts = np.asarray([waypoint.p_part for waypoint in path.waypoints], float)
        endpoints.extend((pts[0], pts[-1]))
        path_segments.extend(zip(pts[:-1], pts[1:]))
    feature_edges=_feature_edges(mesh,feature_angle_deg) if mode in {
        'endpoint','midpoint','corner','edge'} else np.empty((0,2),dtype=int)
    feature_vertices=np.asarray(mesh.vertices)[np.unique(feature_edges)] if len(feature_edges) else np.empty((0,3))
    candidates = []
    if mode == "endpoint":
        candidates = [(p, "endpoint") for p in endpoints]
        candidates.extend((p,"endpoint") for p in feature_vertices)
    elif mode == "midpoint":
        candidates = [((a+b)*.5, "midpoint") for a, b in path_segments]
        vertices=np.asarray(mesh.vertices)
        candidates.extend(((vertices[a]+vertices[b])*.5,"midpoint") for a,b in feature_edges)
    elif mode == "perpendicular":
        candidates = [(_segment_closest(point, a, b), "perpendicular") for a, b in path_segments]
    elif mode == "intersection":
        for index, (a0, a1) in enumerate(path_segments):
            for b0, b1 in path_segments[index+1:]:
                value = _segment_intersection_3d(a0, a1, b0, b1, tolerance)
                if value is not None:
                    candidates.append((value, "intersection"))
    elif mode == "corner":
        candidates = [(np.asarray(vertex), "corner") for vertex in feature_vertices]
    elif mode == "edge":
        candidates = [(_segment_closest(point, np.asarray(mesh.vertices)[a],
                                       np.asarray(mesh.vertices)[b]), "edge")
                      for a, b in feature_edges]
    elif mode == "nearest":
        nearest, distance, _ = trimesh.proximity.closest_point_naive(mesh, point[None, :])
        return nearest[0], "nearest", float(distance[0])
    else:
        _nearest_surface, _surface_distance, nearest_faces = trimesh.proximity.closest_point_naive(
            mesh, point[None, :])
        face_id = int(nearest_faces[0])
        normal = np.asarray(mesh.face_normals[face_id], float)
        normal_offset = float(np.dot(np.asarray(mesh.triangles_center[face_id]), normal))
        axis = np.eye(3)[int(np.argmin(np.abs(normal)))]
        u = axis-np.dot(axis, normal)*normal
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        centers = np.asarray(mesh.triangles_center)
        normals = np.asarray(mesh.face_normals)
        plane_offsets = centers @ normal
        coplanar = ((normals @ normal) > .9995) & \
                   (np.abs(plane_offsets-float(np.dot(centers[face_id], normal))) < 1e-5)
        face_vertices = np.asarray(mesh.vertices)[np.unique(np.asarray(mesh.faces)[coplanar])]
        projected = np.column_stack((face_vertices@u, face_vertices@v))
        center_2d = np.mean(projected, axis=0)
        center_3d = center_2d[0]*u+center_2d[1]*v+normal_offset*normal
        if mode == "center":
            candidates = [(center_3d, "center")]
        else:
            low, high = projected.min(axis=0), projected.max(axis=0)
            for su, sv in ((-1,-1), (1,-1), (-1,1), (1,1)):
                value_2d = center_2d + np.asarray([su, sv])*(high-low)*.25
                candidates.append((value_2d[0]*u+value_2d[1]*v+normal_offset*normal, "quadrant"))
    if not candidates:
        return point, "none", float("inf")
    distances = [float(np.linalg.norm(np.asarray(candidate)-point)) for candidate, _ in candidates]
    index = int(np.argmin(distances))
    if distances[index] > tolerance:
        return point, "none", distances[index]
    snapped = np.asarray(candidates[index][0], float)
    surface, surface_distance, _ = trimesh.proximity.closest_point_naive(mesh, snapped[None, :])
    if float(surface_distance[0]) <= max(tolerance, 1e-6):
        snapped = surface[0]
    elif mode in {"center", "quadrant"}:
        return point, "none", float(distances[index])
    return snapped, candidates[index][1], distances[index]

