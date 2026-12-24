import numpy as np
import trimesh

from weldit.core.path import SeamPath, SeamWaypoint
from weldit.core.path_edit import (PathDocument, copy_path, extend_path, fillet_path,
                                  mirror_path, offset_path, rotate_path, translate_path,
                                  trim_path)
from weldit.core.path_geometry import (arc_path, circle_path, edge_trace_path, line_path,
                                       polyline_path, rectangle_path, spline_path)
from weldit.core.snaps import SNAP_MODES, snap_point


def _box():
    return trimesh.creation.box(extents=(.1, .08, .06))


def _path():
    normal = (0., 0., 1.)
    points = [(-.04, -.02, .03), (0., -.02, .03), (0., .02, .03), (.04, .02, .03)]
    waypoints = []
    for index, point in enumerate(points):
        tangent = np.asarray(points[min(index+1, len(points)-1)])-np.asarray(points[max(index-1, 0)])
        waypoints.append(SeamWaypoint(point, tuple(tangent), normal))
    return SeamPath("test", tuple(waypoints), "test")


def test_draw_tools_generate_surface_constrained_paths():
    mesh = _box()
    line = line_path(mesh, [(-.04, 0, .03), (.04, 0, .03)], .01, .001)
    polyline = polyline_path(mesh, [(-.04, -.02, .03), (0, -.02, .03),
                                    (0, .02, .03), (.04, .02, .03)], .01, .001)
    arc = arc_path(mesh, [(.02, 0, .03), (0, .02, .03), (-.02, 0, .03)], .005, .001)
    circle = circle_path(mesh, (0, 0, .03), (.02, 0, .03), (0, 0, 1), .005, .001)
    rectangle = rectangle_path(mesh, (-.03, -.02, .03), (.03, .02, .03),
                               (0, 0, .03), (1, 0, 0), (0, 1, 0), .01, .001)
    spline = spline_path(mesh, [(-.04, 0, .03), (-.02, .01, .03),
                                (.02, -.01, .03), (.04, 0, .03)], .005, .001)
    edge = edge_trace_path(mesh, (-.05, -.04, .03), (.05, -.04, .03), .01, .002)
    for path in (line, polyline, arc, circle, rectangle, spline, edge):
        points = np.asarray([waypoint.p_part for waypoint in path.waypoints])
        assert len(points) >= 2
        assert np.max(np.abs(points[:, 2]-.03)) < 1e-8
    poly_points = np.asarray([waypoint.p_part for waypoint in polyline.waypoints])
    for control_point in ((-.04,-.02,.03),(0,-.02,.03),(0,.02,.03),(.04,.02,.03)):
        assert np.min(np.linalg.norm(poly_points-np.asarray(control_point),axis=1)) < 1e-8
    arc_points = np.asarray([waypoint.p_part for waypoint in arc.waypoints])
    assert np.min(np.linalg.norm(arc_points-np.asarray((0,.02,.03)),axis=1)) < 1e-8


def test_snap_modes_are_named_and_nearest_projects_to_mesh():
    mesh = _box()
    path = _path()
    point, label, distance = snap_point(mesh, (-.041, -.02, .03), "endpoint", [path], .003)
    assert label == "endpoint" and distance < .003
    assert np.allclose(point, path.waypoints[0].p_part)
    nearest, label, distance = snap_point(mesh, (.01, .01, .031), "nearest", [path])
    assert label == "nearest" and distance < .002
    assert np.isclose(nearest[2], .03)
    for mode in SNAP_MODES:
        snap_point(mesh, (.001, .001, .03), mode, [path], .1)
    fresh_midpoint, label, _ = snap_point(mesh, (.001, -.04, .03),
                                           "midpoint", [], .003)
    assert label == "midpoint"
    assert np.allclose(fresh_midpoint, (0, -.04, .03))


def test_face_center_quadrant_intersection_and_perpendicular_snaps():
    mesh = _box()
    center, label, _ = snap_point(mesh, (.001, 0, .03), "center", [], .01)
    assert label == "center" and np.allclose(center, (0, 0, .03), atol=1e-8)
    quadrant, label, _ = snap_point(mesh, (.025, .02, .03), "quadrant", [], .01)
    assert label == "quadrant" and np.allclose(quadrant, (.025, .02, .03), atol=1e-8)
    horizontal = SeamPath("h", (
        SeamWaypoint((-.04, 0, .03), (1,0,0), (0,0,1)),
        SeamWaypoint((.04, 0, .03), (1,0,0), (0,0,1))))
    vertical = SeamPath("v", (
        SeamWaypoint((0, -.04, .03), (0,1,0), (0,0,1)),
        SeamWaypoint((0, .04, .03), (0,1,0), (0,0,1))))
    crossing, label, distance = snap_point(mesh, (.001, .001, .03), "intersection",
                                           [horizontal, vertical], .01)
    assert label == "intersection" and distance < .002 and np.allclose(crossing, (0,0,.03))
    foot, label, _ = snap_point(mesh, (.011, .006, .03), "perpendicular", [horizontal], .01)
    assert label == "perpendicular" and np.allclose(foot, (.011,0,.03))


def test_path_edits_preserve_layer_and_history():
    path = _path()
    path = SeamPath(path.id, path.waypoints, path.name, layer="root")
    moved = translate_path(path, (.001, 0, 0))
    rotated = rotate_path(moved, (0, 0, 15), (.0, 0, .03))
    mirrored = mirror_path(rotated, "yz")
    copied = copy_path(path, (.01, 0, 0), (0, 0, 10), new_id="copy")
    extended = extend_path(path, .005, .006)
    trimmed = trim_path(extended, .002, .003)
    offset = offset_path(_box(), path, .001, .01)
    rounded = fillet_path(path, .003, 4)
    assert all(item.layer == "root" for item in (moved, rotated, mirrored, copied,
                                                   extended, trimmed, offset, rounded))
    assert len(extended.waypoints) == len(path.waypoints)+2
    assert len(trimmed.waypoints) >= 2
    document = PathDocument([path])
    document.add(copied)
    assert len(document.paths) == 2 and document.undo()
    assert len(document.paths) == 1 and document.redo()
    assert len(document.paths) == 2


def test_fillet_keeps_segments_and_corners_on_multi_corner_path():
    path = _path()
    result = fillet_path(path, .003, 6)
    points = np.asarray([waypoint.p_part for waypoint in result.waypoints])
    assert len(points) > len(path.waypoints)
    assert np.allclose(points[[0, -1], 2], .03)
    assert np.linalg.norm(points[1]-points[0]) > 0

