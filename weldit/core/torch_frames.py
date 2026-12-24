"""TCP orientation conventions for a torch whose local +Z points to its tip."""
import numpy as np


def _unit(v):
    v=np.asarray(v,dtype=float)
    n=np.linalg.norm(v)
    if n<1e-10: raise ValueError("zero-length direction vector")
    return v/n


def rodrigues(axis, angle_rad):
    x,y,z=_unit(axis); c=np.cos(angle_rad); s=np.sin(angle_rad); C=1-c
    return np.array([[c+x*x*C,x*y*C-z*s,x*z*C+y*s],
                     [y*x*C+z*s,c+y*y*C,y*z*C-x*s],
                     [z*x*C-y*s,z*y*C+x*s,c+z*z*C]])


def torch_rotation_part_tcp(tangent_part, normal_part, work_angle_rad=0.0, travel_angle_rad=0.0, roll_rad=0.0):
    """Return R_part_tcp. +X follows travel; +Z runs from flange toward wire tip.

    Surface normal points out of the part. With zero angles, torch +Z points
    into the part (-normal). Positive work rotates about travel +X; positive
    travel rotates about the resulting local +Y; roll rotates about local +Z.
    """
    n=_unit(normal_part)
    tangent=np.asarray(tangent_part,dtype=float)
    tangent=tangent-np.dot(tangent,n)*n
    x=_unit(tangent); z=-n; y=_unit(np.cross(z,x))
    R0=np.column_stack((x,y,z))
    Rx=rodrigues([1,0,0],work_angle_rad)
    Ry=rodrigues([0,1,0],travel_angle_rad)
    Rz=rodrigues([0,0,1],roll_rad)
    return R0@Rx@Ry@Rz


def nozzle_direction_from_tcp_rotation(R_world_tcp):
    """World direction from the wire-tip TCP (red dot) back toward the nozzle tip.

    The TCP's local +Z points from the torch body toward the wire tip, so the
    visible line from the red dot to the nozzle is the opposite direction.
    """
    R = np.asarray(R_world_tcp, dtype=float).reshape(3, 3)
    return _unit(-R[:, 2])


def tcp_axis_from_nozzle_point(tcp_point_body, nozzle_point_body):
    """Return torch-body +Z from a selected nozzle point toward the red TCP."""
    tcp = np.asarray(tcp_point_body, dtype=float).reshape(3)
    nozzle = np.asarray(nozzle_point_body, dtype=float).reshape(3)
    return _unit(tcp - nozzle)
