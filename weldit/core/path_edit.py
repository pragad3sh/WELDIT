"""Pure geometry and history operations for part-frame seam paths."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from .path import SeamPath, SeamWaypoint


def _unit(vector):
    value=np.asarray(vector,float)
    length=float(np.linalg.norm(value))
    if length<1e-10:
        raise ValueError("path edit produced a zero direction")
    return value/length


def _with_waypoints(path,waypoints,**changes):
    values={"id":path.id,"waypoints":tuple(waypoints),"name":path.name,
            "joint_type":path.joint_type,"parameters":path.parameters,
            "travel_direction":path.travel_direction,"enabled":path.enabled,
            "layer":path.layer}
    values.update(changes)
    return SeamPath(**values)


def translate_path(path:SeamPath,translation_part):
    delta=np.asarray(translation_part,float).reshape(3)
    return _with_waypoints(path,[SeamWaypoint(tuple(np.asarray(w.p_part)+delta),
        w.tangent_part,w.normal_a_part,w.normal_b_part) for w in path.waypoints])


def rotate_path(path:SeamPath,rotation_xyz_deg,center_part=(0.,0.,0.)):
    R=Rotation.from_euler("xyz",np.asarray(rotation_xyz_deg,float),degrees=True).as_matrix()
    center=np.asarray(center_part,float).reshape(3)
    waypoints=[]
    for waypoint in path.waypoints:
        p=center+R@(np.asarray(waypoint.p_part)-center)
        tangent=R@np.asarray(waypoint.tangent_part)
        n_a=R@np.asarray(waypoint.normal_a_part)
        n_b=R@np.asarray(waypoint.normal_b_part) if waypoint.normal_b_part is not None else None
        waypoints.append(SeamWaypoint(tuple(p),tuple(tangent),tuple(n_a),
                                      tuple(n_b) if n_b is not None else None))
    return _with_waypoints(path,waypoints)


def mirror_path(path:SeamPath,plane:str,offset_m:float=0.0):
    axes={"xy":(2,2),"xz":(1,1),"yz":(0,0)}
    key=plane.lower()
    if key not in axes: raise ValueError("mirror plane must be XY, XZ or YZ")
    axis=axes[key][0]
    R=np.eye(3);R[axis,axis]=-1.0
    waypoints=[]
    for waypoint in path.waypoints:
        p=R@np.asarray(waypoint.p_part);p[axis]+=2*float(offset_m)
        waypoints.append(SeamWaypoint(tuple(p),tuple(R@np.asarray(waypoint.tangent_part)),
            tuple(R@np.asarray(waypoint.normal_a_part)),
            tuple(R@np.asarray(waypoint.normal_b_part)) if waypoint.normal_b_part is not None else None))
    return _with_waypoints(path,waypoints)


def copy_path(path:SeamPath,translation_part=(0.,0.,0.),rotation_xyz_deg=(0.,0.,0.),
              new_id:str|None=None,center_part=(0.,0.,0.)):
    copied=rotate_path(path,rotation_xyz_deg,center_part)
    copied=translate_path(copied,translation_part)
    identifier=new_id or f"{path.id}_copy"
    return _with_waypoints(copied,copied.waypoints,id=identifier,
                           name=f"{path.name} copy",enabled=path.enabled)


def offset_path(mesh:trimesh.Trimesh,path:SeamPath,distance_m:float,
                snap_tolerance_m:float=0.008):
    distance=float(distance_m)
    proposed=[]
    for waypoint in path.waypoints:
        side=_unit(np.cross(waypoint.tangent_part,waypoint.bisector_part))
        proposed.append(np.asarray(waypoint.p_part)+distance*side)
    points,errors,faces=trimesh.proximity.closest_point_naive(mesh,np.asarray(proposed))
    if float(np.max(errors))>snap_tolerance_m:
        raise ValueError(f"offset leaves the part surface by up to {np.max(errors)*1000:.1f} mm")
    result=[]
    for index,(point,waypoint,face) in enumerate(zip(points,path.waypoints,faces)):
        if index==0: tangent=points[1]-points[0]
        elif index==len(points)-1: tangent=points[-1]-points[-2]
        else: tangent=points[index+1]-points[index-1]
        result.append(SeamWaypoint(tuple(point),tuple(_unit(tangent)),
            tuple(waypoint.normal_a_part),
            tuple(waypoint.normal_b_part) if waypoint.normal_b_part is not None else None))
    return _with_waypoints(path,result)


def _interpolate_waypoint(a:SeamWaypoint,b:SeamWaypoint,t:float,point=None):
    t=float(np.clip(t,0.,1.))
    p=(1-t)*np.asarray(a.p_part)+t*np.asarray(b.p_part) if point is None else np.asarray(point,float)
    tangent=_unit((1-t)*np.asarray(a.tangent_part)+t*np.asarray(b.tangent_part))
    n_a=_unit((1-t)*np.asarray(a.normal_a_part)+t*np.asarray(b.normal_a_part))
    n_b=None
    if a.normal_b_part is not None and b.normal_b_part is not None:
        n_b=_unit((1-t)*np.asarray(a.normal_b_part)+t*np.asarray(b.normal_b_part))
    return SeamWaypoint(tuple(p),tuple(tangent),tuple(n_a),tuple(n_b) if n_b is not None else None)


def _sample_by_distance(path:SeamPath,start_m:float,end_m:float):
    points=np.asarray([w.p_part for w in path.waypoints],float)
    lengths=np.linalg.norm(np.diff(points,axis=0),axis=1)
    cumulative=np.r_[0.,np.cumsum(lengths)]
    total=float(cumulative[-1]);start=max(0.,float(start_m));end=max(0.,float(end_m))
    if total-start-end<1e-5:
        raise ValueError("trim removes the complete path")
    distances=[start]+[float(value) for value in cumulative[1:-1] if start<value<total-end]+[total-end]
    result=[]
    for distance in distances:
        segment=min(int(np.searchsorted(cumulative,distance,side="right")-1),len(lengths)-1)
        ratio=0. if lengths[segment]<1e-12 else (distance-cumulative[segment])/lengths[segment]
        result.append(_interpolate_waypoint(path.waypoints[segment],path.waypoints[segment+1],ratio))
    return result


def trim_path(path:SeamPath,start_m:float=0.,end_m:float=0.):
    return _with_waypoints(path,_sample_by_distance(path,start_m,end_m))


def extend_path(path:SeamPath,start_m:float=0.,end_m:float=0.):
    points=[np.asarray(w.p_part,float) for w in path.waypoints]
    result=list(path.waypoints)
    first=path.waypoints[0];last=path.waypoints[-1]
    if start_m>0:
        p=points[0]-float(start_m)*_unit(first.tangent_part)
        result.insert(0,SeamWaypoint(tuple(p),first.tangent_part,first.normal_a_part,first.normal_b_part))
    if end_m>0:
        p=points[-1]+float(end_m)*_unit(last.tangent_part)
        result.append(SeamWaypoint(tuple(p),last.tangent_part,last.normal_a_part,last.normal_b_part))
    return _with_waypoints(path,result)


def fillet_path(path:SeamPath,radius_m:float,samples_per_corner:int=5):
    radius=float(radius_m)
    if radius<=0: raise ValueError("fillet radius must be positive")
    source=path.waypoints;result=[source[0]]
    for index in range(1,len(source)-1):
        previous,corner,following=source[index-1:index+2]
        p0=np.asarray(previous.p_part);p1=np.asarray(corner.p_part);p2=np.asarray(following.p_part)
        incoming=_unit(p1-p0);outgoing=_unit(p2-p1)
        plane=np.cross(incoming,outgoing);plane_length=float(np.linalg.norm(plane))
        turn=float(np.arccos(np.clip(np.dot(incoming,outgoing),-1.,1.)))
        if plane_length<1e-7 or turn<np.deg2rad(2) or abs(np.pi-turn)<1e-4:
            result.append(corner);continue
        plane/=plane_length
        trim=radius*np.tan(turn/2)
        trim=min(trim,.45*float(np.linalg.norm(p1-p0)),.45*float(np.linalg.norm(p2-p1)))
        actual_radius=trim/np.tan(turn/2)
        entry=p1-trim*incoming;exit=p1+trim*outgoing
        left=_unit(np.cross(plane,incoming));center=entry+actual_radius*left
        start_vec=entry-center;end_vec=exit-center
        sweep=float(np.arctan2(np.dot(plane,np.cross(start_vec,end_vec)),np.dot(start_vec,end_vec)))
        if sweep<0:sweep+=2*np.pi
        count=max(2,int(samples_per_corner))
        # Keep the straight lead-in point before each rounded corner. Without
        # this, paths with several corners lose their intermediate segments.
        entry_waypoint=_interpolate_waypoint(previous,corner,1.0-trim/max(np.linalg.norm(p1-p0),1e-12),entry)
        if np.linalg.norm(np.asarray(entry_waypoint.p_part)-np.asarray(result[-1].p_part))>1e-8:
            result.append(entry_waypoint)
        for sample in range(count+1):
            angle=sweep*sample/count
            radial=Rotation.from_rotvec(plane*angle).apply(start_vec)
            p=center+radial
            tangent=_unit(np.cross(plane,radial))
            alpha=(sample/count)
            n_a=_unit((1-alpha)*np.asarray(corner.normal_a_part)+alpha*np.asarray(following.normal_a_part))
            n_b=None
            if corner.normal_b_part is not None and following.normal_b_part is not None:
                n_b=_unit((1-alpha)*np.asarray(corner.normal_b_part)+alpha*np.asarray(following.normal_b_part))
            result.append(SeamWaypoint(tuple(p),tuple(tangent),tuple(n_a),
                                       tuple(n_b) if n_b is not None else None))
        # The next iteration starts from this rounded corner's exit and adds
        # the next straight lead-in. Preserve the final exit before the end.
    result.append(source[-1])
    # Each rounded corner replaces its source vertex. Consecutive original
    # vertices remain, except the corner points emitted above.
    compact=[result[0]]
    for waypoint in result[1:]:
        if np.linalg.norm(np.asarray(waypoint.p_part)-np.asarray(compact[-1].p_part))>1e-8:
            compact.append(waypoint)
    return _with_waypoints(path,compact)


@dataclass
class PathDocument:
    """Path list with bounded, JSON-safe undo/redo snapshots."""
    paths:list[SeamPath]
    history_limit:int=100

    def __post_init__(self):
        self.paths=list(self.paths)
        self._undo=[];self._redo=[]

    @staticmethod
    def _clone(paths):
        return [SeamPath.from_dict(path.to_dict()) for path in paths]

    def replace(self,paths):
        updated=list(paths)
        if [p.to_dict() for p in updated]==[p.to_dict() for p in self.paths]:return
        self._undo.append(self._clone(self.paths))
        if len(self._undo)>self.history_limit:self._undo.pop(0)
        self._redo.clear();self.paths=updated

    def add(self,path):self.replace([*self.paths,path])

    def delete(self,path_id):self.replace([path for path in self.paths if path.id!=path_id])

    def undo(self):
        if not self._undo:return False
        self._redo.append(self._clone(self.paths));self.paths=self._undo.pop();return True

    def redo(self):
        if not self._redo:return False
        self._undo.append(self._clone(self.paths));self.paths=self._redo.pop();return True
