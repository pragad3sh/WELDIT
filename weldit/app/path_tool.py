"""Convert two picked surface points into a sampled part-frame seam."""
from __future__ import annotations

import numpy as np
import trimesh

from weldit.core.path import SeamPath, SeamWaypoint


def face_normal_near_pick(mesh: trimesh.Trimesh, p_part, normal_hint_part):
    """Use the picked direction to choose a flat CAD face at an edge/tie."""
    point=np.asarray(p_part,dtype=float).reshape(3)
    hint=np.asarray(normal_hint_part,dtype=float).reshape(3)
    hint/=np.linalg.norm(hint)
    triangles=np.asarray(mesh.triangles)
    repeated=np.repeat(point[None,:],len(triangles),axis=0)
    closest=trimesh.triangles.closest_point(triangles,repeated)
    distances=np.linalg.norm(closest-point,axis=1)
    minimum=float(np.min(distances))
    candidates=np.flatnonzero(distances<=minimum+1e-6)
    normals=np.asarray(mesh.face_normals)[candidates]
    index=int(np.argmax(normals@hint))
    normal=normals[index].copy()
    if np.dot(normal,hint)<0:
        normal=-normal
    return normal/np.linalg.norm(normal)


def seam_from_surface_points(mesh: trimesh.Trimesh, p_start_part, p_end_part,
                             spacing_m: float, snap_tolerance_m: float,
                             seam_id: str = "picked_seam", normal_start_part=None,
                             normal_end_part=None, corner_bisector_threshold_deg: float=25.0) -> SeamPath:
    """Project a two-click line onto a design mesh and keep its normals in part frame.

    The projection must stay within ``snap_tolerance_m`` at every sample. This
    rejects a straight chord through a hollow/curved part instead of silently
    creating a seam away from its surface.
    """
    p_start_part=np.asarray(p_start_part,dtype=float).reshape(3)
    p_end_part=np.asarray(p_end_part,dtype=float).reshape(3)
    length=float(np.linalg.norm(p_end_part-p_start_part))
    if length<1e-5:
        raise ValueError("Pick two distinct points for the seam.")
    if spacing_m<=0 or snap_tolerance_m<0:
        raise ValueError("Path spacing must be positive and snap tolerance nonnegative.")
    count=max(2,int(np.ceil(length/spacing_m))+1)
    chord=np.linspace(p_start_part,p_end_part,count)
    surface_points,distances,face_ids=trimesh.proximity.closest_point_naive(mesh,chord)
    worst=float(np.max(distances))
    if worst>snap_tolerance_m:
        raise ValueError(f"The straight seam leaves the surface by up to {worst*1000:.1f} mm; split it into shorter paths.")
    corner_normals=None
    if normal_start_part is None or normal_end_part is None:
        normals=np.asarray(mesh.face_normals)[np.asarray(face_ids,dtype=int)]
    else:
        n_start=np.asarray(normal_start_part,dtype=float).reshape(3)
        n_end=np.asarray(normal_end_part,dtype=float).reshape(3)
        n_start/=np.linalg.norm(n_start); n_end/=np.linalg.norm(n_end)
        dot=float(np.clip(np.dot(n_start,n_end),-1.0,1.0))
        spread_deg=float(np.rad2deg(np.arccos(dot)))
        if spread_deg>=corner_bisector_threshold_deg:
            # Two clicks on adjacent faces define a corner seam; use the
            # constant face-normal bisector along its length.
            bisector=n_start+n_end
            if np.linalg.norm(bisector)<1e-8:
                raise ValueError("Picked surface normals point in opposite directions.")
            normals=np.tile(bisector/np.linalg.norm(bisector),(count,1))
            corner_normals=(n_start.copy(),n_end.copy())
        else:
            normals=(1-np.linspace(0,1,count)[:,None])*n_start+np.linspace(0,1,count)[:,None]*n_end
    normal_lengths=np.linalg.norm(normals,axis=1,keepdims=True)
    if np.any(normal_lengths<1e-8):
        raise ValueError("Could not determine a stable surface normal along the seam.")
    normals/=normal_lengths
    travel=(p_end_part-p_start_part)/length
    waypoints=tuple(SeamWaypoint(tuple(map(float,p)),tuple(map(float,travel)),
                    tuple(map(float,corner_normals[0] if corner_normals else n)),
                    tuple(map(float,corner_normals[1])) if corner_normals else None)
                    for p,n in zip(surface_points,normals))
    return SeamPath(seam_id,waypoints)
