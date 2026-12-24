"""Rigid transforms using explicit source and destination frame names."""
import numpy as np


def transform_from_rpy_translation(translation_xyz, rpy_rad):
    roll, pitch, yaw = np.asarray(rpy_rad, dtype=float)
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    qx, qy, qz, qw = (sr*cp*cy-cr*sp*sy, cr*sp*cy+sr*cp*sy,
                      cr*cp*sy-sr*sp*cy, cr*cp*cy+sr*sp*sy)
    T = np.eye(4)
    T[:3, :3] = [[1-2*(qy*qy+qz*qz), 2*(qx*qy-qz*qw), 2*(qx*qz+qy*qw)],
                 [2*(qx*qy+qz*qw), 1-2*(qx*qx+qz*qz), 2*(qy*qz-qx*qw)],
                 [2*(qx*qz-qy*qw), 2*(qy*qz+qx*qw), 1-2*(qx*qx+qy*qy)]]
    T[:3, 3] = translation_xyz
    return T


def quaternion_xyzw_to_matrix(quaternion_xyzw):
    q = np.asarray(quaternion_xyzw, dtype=float)
    q = q / np.linalg.norm(q)
    return transform_from_rpy_translation([0, 0, 0], [0, 0, 2*np.arctan2(q[2], q[3])]) if np.allclose(q[:2], 0) else _quat_matrix(q)


def _quat_matrix(q):
    x,y,z,w=q
    T=np.eye(4); T[:3,:3]=[[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)], [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)], [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]]
    return T


def inverse_transform(T_world_part):
    T_part_world = np.eye(4)
    T_part_world[:3, :3] = T_world_part[:3, :3].T
    T_part_world[:3, 3] = -T_part_world[:3, :3] @ T_world_part[:3, 3]
    return T_part_world


def compose_transforms(T_world_parent, T_parent_child):
    return np.asarray(T_world_parent) @ np.asarray(T_parent_child)


def transform_points(T_world_part, points_part):
    points_part = np.asarray(points_part, dtype=float)
    return points_part @ T_world_part[:3, :3].T + T_world_part[:3, 3]
