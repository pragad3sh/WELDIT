"""Serializable weld seams and waypoints, all expressed in the design part frame."""
from dataclasses import dataclass, field
import numpy as np
from .transforms import transform_points


def _unit(v):
    a=np.asarray(v,dtype=float); n=float(np.linalg.norm(a))
    if n < 1e-10: raise ValueError("direction vectors must be nonzero")
    return a/n


@dataclass(frozen=True)
class SeamWaypoint:
    p_part: tuple[float,float,float]
    tangent_part: tuple[float,float,float]
    normal_a_part: tuple[float,float,float]
    normal_b_part: tuple[float,float,float] | None = None

    def __post_init__(self):
        object.__setattr__(self,"p_part",tuple(map(float,self.p_part)))
        object.__setattr__(self,"tangent_part",tuple(_unit(self.tangent_part)))
        object.__setattr__(self,"normal_a_part",tuple(_unit(self.normal_a_part)))
        if self.normal_b_part is not None:
            object.__setattr__(self,"normal_b_part",tuple(_unit(self.normal_b_part)))

    @property
    def bisector_part(self):
        if self.normal_b_part is None: return np.asarray(self.normal_a_part,dtype=float)
        return _unit(np.asarray(self.normal_a_part)+np.asarray(self.normal_b_part))

    @property
    def normal_part(self):
        """Compatibility alias for the former single normal schema."""
        return tuple(self.bisector_part)

    def to_dict(self):
        return {"p_part":self.p_part,"tangent_part":self.tangent_part,
                "normal_a_part":self.normal_a_part,"normal_b_part":self.normal_b_part}

    @classmethod
    def from_dict(cls,data):
        # Migrate v1 waypoints {p_part, normal_part}; infer tangent later if absent.
        return cls(tuple(data["p_part"]),tuple(data.get("tangent_part",(0,1,0))),
                   tuple(data.get("normal_a_part",data.get("normal_part",(0,0,1)))),
                   tuple(data["normal_b_part"]) if data.get("normal_b_part") is not None else None)


@dataclass(frozen=True)
class SeamPath:
    id: str
    waypoints: tuple[SeamWaypoint,...]
    name: str = ""
    joint_type: str = "fillet_t"
    parameters: dict = field(default_factory=dict)
    travel_direction: str = "push"
    enabled: bool = True
    layer: str = "weld"

    def __post_init__(self):
        if len(self.waypoints)<2: raise ValueError("a seam needs at least two waypoints")
        if self.joint_type not in {"fillet_t","lap","butt","corner"}: raise ValueError(self.joint_type)
        if self.travel_direction not in {"push","drag"}: raise ValueError(self.travel_direction)
        if not self.layer.strip(): raise ValueError("path layer cannot be empty")
        if not self.name: object.__setattr__(self,"name",self.id)
        object.__setattr__(self,"waypoints",tuple(self.waypoints))
        object.__setattr__(self,"parameters",dict(self.parameters))

    @property
    def travel_direction_part(self):
        direction=np.asarray(self.waypoints[0].tangent_part,dtype=float)
        return tuple(direction if self.travel_direction=="push" else -direction)

    def effective_parameters(self,defaults):
        return {**defaults,**self.parameters}

    def points_in_world(self,T_world_part):
        return transform_points(np.asarray(T_world_part),[w.p_part for w in self.waypoints])

    def normals_in_world(self,T_world_part):
        normals=np.asarray([w.bisector_part for w in self.waypoints],dtype=float)
        normals=normals@np.asarray(T_world_part)[:3,:3].T
        return normals/np.linalg.norm(normals,axis=1,keepdims=True)

    def tangents_in_world(self,T_world_part):
        tangents=np.asarray([w.tangent_part for w in self.waypoints],dtype=float)
        tangents=tangents@np.asarray(T_world_part)[:3,:3].T
        if self.travel_direction=="drag": tangents=-tangents
        return tangents/np.linalg.norm(tangents,axis=1,keepdims=True)

    def transformed(self,T_world_part):
        T=np.asarray(T_world_part,dtype=float); R=T[:3,:3]
        transformed=[]
        for w in self.waypoints:
            tangent=R@np.asarray(w.tangent_part)
            n_a=R@np.asarray(w.normal_a_part)
            n_b=R@np.asarray(w.normal_b_part) if w.normal_b_part is not None else None
            transformed.append(SeamWaypoint(tuple(transform_points(T,[w.p_part])[0]),tuple(tangent),tuple(n_a),tuple(n_b) if n_b is not None else None))
        return SeamPath(self.id,tuple(transformed),self.name,self.joint_type,self.parameters,
                        self.travel_direction,self.enabled,self.layer)

    def to_dict(self):
        return {"id":self.id,"name":self.name,"waypoints":[w.to_dict() for w in self.waypoints],
                "joint_type":self.joint_type,"parameters":self.parameters,
                "travel_direction":self.travel_direction,"enabled":self.enabled,
                "layer":self.layer}

    @classmethod
    def from_dict(cls,data):
        legacy_tangent=data.get("travel_direction_part",(0,1,0))
        waypoints=tuple(SeamWaypoint.from_dict({**w,"tangent_part":w.get("tangent_part",legacy_tangent)})
                        for w in data["waypoints"])
        return cls(data["id"],waypoints,
                   data.get("name",data["id"]),data.get("joint_type","fillet_t"),
                   data.get("parameters",{}),data.get("travel_direction","push"),
                   data.get("enabled",True),data.get("layer","weld"))
