"""Serializable, MuJoCo-independent scene model."""
from dataclasses import dataclass, field
import hashlib, json
from pathlib import Path
import numpy as np
from .transforms import transform_points
from .path import SeamPath


def mesh_hash(mesh_bytes: bytes) -> str:
    return hashlib.sha256(mesh_bytes).hexdigest()


@dataclass
class PartDesign:
    mesh_hash: str
    mesh_path: str
    units: str = "m"
    weld_paths: list = field(default_factory=list)
    snap_features: list = field(default_factory=list)
    weld_parameters: dict = field(default_factory=dict)
    name: str = ""


@dataclass
class PartInstance:
    id: str
    design_hash: str
    T_world_part: list = field(default_factory=lambda: np.eye(4).tolist())
    source: str = "manual"
    match_score: float | None = None
    workpiece_id: str | None = None


@dataclass
class SimulatedWorkpiece:
    """A physical simulated part with ground-truth design and pose."""
    id: str
    design_hash: str
    T_world_part: list = field(default_factory=lambda: np.eye(4).tolist())


@dataclass
class Scene:
    designs: dict[str, PartDesign] = field(default_factory=dict)
    instances: dict[str, PartInstance] = field(default_factory=dict)
    hovered_id: str | None = None
    selected_id: str | None = None
    workpieces: dict[str, SimulatedWorkpiece] = field(default_factory=dict)

    def add_design(self, design): self.designs[design.mesh_hash] = design
    def remove_design(self, design_hash):
        if any(i.design_hash == design_hash for i in self.instances.values()): raise ValueError("design is in use")
        self.designs.pop(design_hash)
    def add_instance(self, instance):
        if instance.design_hash not in self.designs: raise KeyError(instance.design_hash)
        if instance.id in self.instances: raise ValueError(instance.id)
        self.instances[instance.id] = instance
    def add_workpiece(self, workpiece):
        if workpiece.design_hash not in self.designs: raise KeyError(workpiece.design_hash)
        if workpiece.id in self.workpieces: raise ValueError(workpiece.id)
        self.workpieces[workpiece.id] = workpiece
    def remove_workpiece(self, workpiece_id):
        self.workpieces.pop(workpiece_id)
        linked = [key for key, value in self.instances.items() if value.workpiece_id == workpiece_id]
        for instance_id in linked:
            self.remove_instance(instance_id)
    def reset_table(self):
        self.workpieces.clear()
        self.instances.clear()
        self.hovered_id = None
        self.selected_id = None
    def remove_instance(self, instance_id):
        self.instances.pop(instance_id)
        if self.selected_id == instance_id: self.selected_id = None
        if self.hovered_id == instance_id: self.hovered_id = None
    def select(self, instance_id):
        if instance_id is not None and instance_id not in self.instances: raise KeyError(instance_id)
        self.selected_id = instance_id
    def instance_paths_in_world(self, instance_id):
        instance = self.instances[instance_id]; design = self.designs[instance.design_hash]
        T_world_part = np.asarray(instance.T_world_part, dtype=float)
        output=[]
        for path in design.weld_paths:
            if isinstance(path,SeamPath): output.append(path.transformed(T_world_part))
            elif isinstance(path,dict) and "waypoints" in path: output.append(SeamPath.from_dict(path).transformed(T_world_part))
            else: output.append(transform_points(T_world_part,path).tolist())
        return output
    def instance_seams_in_world(self, instance_id):
        instance=self.instances[instance_id]; design=self.designs[instance.design_hash]
        T_world_part=np.asarray(instance.T_world_part,dtype=float)
        return [path.transformed(T_world_part) if isinstance(path,SeamPath) else SeamPath.from_dict(path).transformed(T_world_part)
                for path in design.weld_paths if isinstance(path,SeamPath) or (isinstance(path,dict) and "waypoints" in path)]
    def obstacle_instances(self, selected_id): return [i for key,i in self.instances.items() if key != selected_id]
    def save(self, path):
        designs={}
        for key,design in self.designs.items():
            value=vars(design).copy()
            value["weld_paths"]=[path.to_dict() if isinstance(path,SeamPath) else path for path in design.weld_paths]
            designs[key]=value
        data={"designs":designs,"instances":{k:vars(v) for k,v in self.instances.items()},
              "workpieces":{k:vars(v) for k,v in self.workpieces.items()},
              "hovered_id":self.hovered_id,"selected_id":self.selected_id}
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")
    @classmethod
    def load(cls, path):
        data=json.loads(Path(path).read_text(encoding="utf-8"))
        designs={}
        for k,v in data["designs"].items():
            v["weld_paths"]=[SeamPath.from_dict(path) if isinstance(path,dict) and "waypoints" in path else path for path in v.get("weld_paths",[])]
            designs[k]=PartDesign(**v)
        instances = {k:PartInstance(**v) for k,v in data["instances"].items()}
        if "workpieces" in data:
            workpieces = {k:SimulatedWorkpiece(**v) for k,v in data.get("workpieces", {}).items()}
        else:
            # Old scene files stored the physical pose only on each instance.
            # Migrate that pose into an explicit workpiece and link the belief.
            workpieces = {}
            for instance_id, instance in instances.items():
                workpiece_id = f"legacy_{instance_id}"
                workpieces[workpiece_id] = SimulatedWorkpiece(
                    workpiece_id, instance.design_hash, list(instance.T_world_part))
                instance.workpiece_id = workpiece_id
        return cls(designs=designs, instances=instances, hovered_id=data.get("hovered_id"),
                   selected_id=data.get("selected_id"), workpieces=workpieces)
