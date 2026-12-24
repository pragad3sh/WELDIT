"""Surface-constrained creation of CAD-frame seam paths."""
from __future__ import annotations

from uuid import uuid4
import numpy as np
import trimesh

from .path import SeamPath, SeamWaypoint


def _unit(value):
    array = np.asarray(value, float)
    norm = float(np.linalg.norm(array))
    if norm < 1e-10:
        raise ValueError("drawing geometry contains a zero direction")
    return array / norm


def _resample_polyline(points, spacing_m):
    points = np.asarray(points, float).reshape(-1, 3)
    if len(points) < 2 or spacing_m <= 0:
        raise ValueError("drawing needs two points and positive spacing")
    segments = np.diff(points, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    if np.any(lengths < 1e-8):
        keep = np.r_[True, lengths >= 1e-8]
        points = points[keep]
        segments = np.diff(points, axis=0)
        lengths = np.linalg.norm(segments, axis=1)
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    total = float(cumulative[-1])
    if total < 1e-5:
        raise ValueError("drawn path is too short")
    # Preserve every user-picked control point and feature-edge vertex in
    # addition to the regular spacing samples.
    distances = np.unique(np.r_[np.arange(0.0, total, float(spacing_m)),
                                cumulative, total])
    sampled = []
    for distance in distances:
        segment = min(int(np.searchsorted(cumulative, distance, side="right") - 1), len(lengths)-1)
        fraction = (distance - cumulative[segment]) / max(lengths[segment], 1e-12)
        sampled.append((1.0-fraction)*points[segment] + fraction*points[segment+1])
    return np.asarray(sampled)


def _catmull_rom(points, samples_per_segment=8):
    points = np.asarray(points, float).reshape(-1, 3)
    if len(points) < 3:
        return points
    extended = np.vstack((points[0], points, points[-1]))
    result = []
    for index in range(1, len(extended)-2):
        p0, p1, p2, p3 = extended[index-1:index+3]
        for t in np.linspace(0.0, 1.0, int(samples_per_segment), endpoint=False):
            t2, t3 = t*t, t*t*t
            result.append(.5*((2*p1) + (-p0+p2)*t + (2*p0-5*p1+4*p2-p3)*t2 +
                              (-p0+3*p1-3*p2+p3)*t3))
    result.append(points[-1])
    return np.asarray(result)


def _project_path(mesh, raw_points, spacing_m, snap_tolerance_m, *,
                  path_id=None, name=None, layer="weld", joint_type="fillet_t"):
    dense = _resample_polyline(raw_points, spacing_m)
    surface, distances, faces = trimesh.proximity.closest_point_naive(mesh, dense)
    worst = float(np.max(distances))
    if worst > float(snap_tolerance_m):
        raise ValueError(f"drawn path leaves the CAD surface by up to {worst*1000:.1f} mm")
    normals = np.asarray(mesh.face_normals)[np.asarray(faces, dtype=int)]
    points = np.asarray(surface, float)
    waypoints = []
    for index, (point, normal) in enumerate(zip(points, normals)):
        if index == 0:
            tangent = points[1]-points[0]
        elif index == len(points)-1:
            tangent = points[-1]-points[-2]
        else:
            tangent = points[index+1]-points[index-1]
        waypoints.append(SeamWaypoint(tuple(point), tuple(_unit(tangent)), tuple(_unit(normal))))
    identifier = path_id or uuid4().hex[:12]
    return SeamPath(identifier, tuple(waypoints), name or f"Seam {identifier[:6]}",
                    joint_type=joint_type, layer=layer)


def line_path(mesh, points_part, spacing_m, snap_tolerance_m, **kwargs):
    if len(points_part) != 2:
        raise ValueError("line needs exactly two surface points")
    return _project_path(mesh, points_part, spacing_m, snap_tolerance_m, **kwargs)


def polyline_path(mesh, points_part, spacing_m, snap_tolerance_m, **kwargs):
    return _project_path(mesh, points_part, spacing_m, snap_tolerance_m, **kwargs)


def arc_path(mesh, points_part, spacing_m, snap_tolerance_m, **kwargs):
    """Create the minor/major arc through three picked surface points."""
    points = np.asarray(points_part, float).reshape(3, 3)
    p0, p1, p2 = points
    a, b = p1-p0, p2-p0
    normal = np.cross(a, b)
    normal_sq = float(np.dot(normal, normal))
    if normal_sq < 1e-14:
        raise ValueError("arc picks must not be collinear")
    center = p0 + (np.dot(a, a)*np.cross(b, normal) +
                   np.dot(b, b)*np.cross(normal, a)) / (2.0*normal_sq)
    radius = float(np.linalg.norm(p0-center))
    axis = _unit(normal)
    x_axis = _unit(p0-center)
    y_axis = _unit(np.cross(axis, x_axis))
    angles = [float(np.arctan2(np.dot(point-center, y_axis),
                               np.dot(point-center, x_axis))) for point in points]
    end = angles[2] % (2*np.pi)
    middle = angles[1] % (2*np.pi)
    sweep = end if middle <= end else end-2*np.pi
    if abs(sweep) < 1e-5:
        raise ValueError("arc span is too small")
    count = max(8, int(np.ceil(abs(sweep)*radius/max(float(spacing_m), 1e-4))))
    middle_signed = middle if sweep > 0 else middle-2*np.pi
    theta = np.r_[np.linspace(0.0, sweep, count+1), middle_signed]
    theta = np.sort(theta) if sweep > 0 else np.sort(theta)[::-1]
    raw = center + radius*(np.cos(theta)[:, None]*x_axis + np.sin(theta)[:, None]*y_axis)
    return _project_path(mesh, raw, spacing_m, snap_tolerance_m, **kwargs)


def circle_path(mesh, center_part, radius_point_part, plane_normal_part,
                spacing_m, snap_tolerance_m, **kwargs):
    center = np.asarray(center_part, float)
    normal = _unit(plane_normal_part)
    radial = np.asarray(radius_point_part, float)-center
    radial -= np.dot(radial, normal)*normal
    radius = float(np.linalg.norm(radial))
    if radius < 1e-5:
        raise ValueError("circle radius is too small")
    x_axis = radial/radius
    y_axis = _unit(np.cross(normal, x_axis))
    count = max(12, int(np.ceil(2*np.pi*radius/max(float(spacing_m), 1e-4))))
    theta = np.linspace(0.0, 2*np.pi, count+1)
    raw = center + radius*(np.cos(theta)[:, None]*x_axis + np.sin(theta)[:, None]*y_axis)
    return _project_path(mesh, raw, spacing_m, snap_tolerance_m, **kwargs)


def rectangle_path(mesh, first_part, opposite_part, plane_origin_part,
                   plane_u_part, plane_v_part, spacing_m, snap_tolerance_m, **kwargs):
    origin = np.asarray(plane_origin_part, float)
    u, v = _unit(plane_u_part), _unit(plane_v_part)
    a, b = np.asarray(first_part, float)-origin, np.asarray(opposite_part, float)-origin
    au, av = float(np.dot(a, u)), float(np.dot(a, v))
    bu, bv = float(np.dot(b, u)), float(np.dot(b, v))
    corners = [origin+au*u+av*v, origin+bu*u+av*v,
               origin+bu*u+bv*v, origin+au*u+bv*v, origin+au*u+av*v]
    return _project_path(mesh, corners, spacing_m, snap_tolerance_m, **kwargs)


def spline_path(mesh, control_points_part, spacing_m, snap_tolerance_m, **kwargs):
    if len(control_points_part) < 3:
        raise ValueError("spline needs at least three picked control points")
    return _project_path(mesh, _catmull_rom(control_points_part), spacing_m,
                         snap_tolerance_m, **kwargs)


def edge_trace_path(mesh, start_part, end_part, spacing_m, snap_tolerance_m,
                    feature_angle_deg=25.0, **kwargs):
    """Trace a sharp/boundary feature-edge route between two surface picks."""
    vertices = np.asarray(mesh.vertices, float)
    all_edges = np.asarray(mesh.edges_unique, dtype=int)
    edge_lookup = {tuple(sorted(map(int, edge))): index
                   for index, edge in enumerate(all_edges)}
    feature_ids = set(np.flatnonzero(np.bincount(
        np.asarray(mesh.edges_unique_inverse, int), minlength=len(all_edges)) == 1).tolist())
    threshold = np.deg2rad(float(feature_angle_deg))
    for edge, angle in zip(np.asarray(mesh.face_adjacency_edges, int),
                           np.asarray(mesh.face_adjacency_angles, float)):
        if float(angle) >= threshold:
            feature_ids.add(edge_lookup[tuple(sorted(map(int, edge)))])
    if not feature_ids:
        raise ValueError("the imported mesh has no boundary or sharp edges to trace")
    edges = all_edges[np.asarray(sorted(feature_ids), int)]
    lengths = np.linalg.norm(vertices[edges[:, 0]]-vertices[edges[:, 1]], axis=1)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    rows = np.r_[edges[:, 0], edges[:, 1]]
    cols = np.r_[edges[:, 1], edges[:, 0]]
    data = np.r_[lengths, lengths]
    graph = coo_matrix((data, (rows, cols)), shape=(len(vertices), len(vertices))).tocsr()
    feature_vertices = np.unique(edges)
    start_point, end_point = np.asarray(start_part, float), np.asarray(end_part, float)
    start = int(feature_vertices[np.argmin(np.linalg.norm(vertices[feature_vertices]-start_point, axis=1))])
    end = int(feature_vertices[np.argmin(np.linalg.norm(vertices[feature_vertices]-end_point, axis=1))])
    if (np.linalg.norm(vertices[start]-start_point) > float(snap_tolerance_m) or
            np.linalg.norm(vertices[end]-end_point) > float(snap_tolerance_m)):
        raise ValueError("edge trace picks must be near a sharp or boundary mesh edge")
    distances, predecessors = dijkstra(graph, indices=start, return_predecessors=True)
    if not np.isfinite(distances[end]):
        raise ValueError("no connected mesh-edge route joins the picked points")
    route = [end]
    while route[-1] != start:
        prior = int(predecessors[route[-1]])
        if prior < 0:
            raise ValueError("mesh-edge tracing could not reconstruct the route")
        route.append(prior)
    route.reverse()
    return _project_path(mesh, vertices[route], spacing_m, snap_tolerance_m, **kwargs)

