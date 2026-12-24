"""Pure-Python owner for mutable application scene and derived state."""
from __future__ import annotations
from dataclasses import dataclass,field
from uuid import uuid4
import numpy as np
from .scene import Scene,PartDesign,PartInstance,SimulatedWorkpiece


@dataclass
class AppState:
    scene: Scene = field(default_factory=Scene)
    latest_scan_metadata: dict | None = None
    sync_result: object | None = None
    current_plan: object | None = None
    plan_stale: bool = False

    def add_design(self,design:PartDesign):
        self.scene.add_design(design);self.invalidate_plan_on_change();return design

    def add_instance(self,design,pose,source="manual",match_score=None,workpiece_id=None):
        design_hash=design.mesh_hash if isinstance(design,PartDesign) else str(design)
        if isinstance(design,PartDesign) and design_hash not in self.scene.designs:self.scene.add_design(design)
        if workpiece_id is not None and workpiece_id not in self.scene.workpieces:
            raise KeyError(workpiece_id)
        instance=PartInstance(uuid4().hex,design_hash,np.asarray(pose,dtype=float).tolist(),source,match_score,workpiece_id)
        self.scene.add_instance(instance);self.invalidate_plan_on_change();return instance

    def remove_instance(self,instance_id):
        self.scene.remove_instance(instance_id);self.invalidate_plan_on_change()

    def add_workpiece(self,design,pose,workpiece_id=None):
        design_hash=design.mesh_hash if isinstance(design,PartDesign) else str(design)
        if isinstance(design,PartDesign) and design_hash not in self.scene.designs:
            self.scene.add_design(design)
        workpiece=SimulatedWorkpiece(workpiece_id or uuid4().hex,design_hash,
                                     np.asarray(pose,dtype=float).tolist())
        self.scene.add_workpiece(workpiece)
        self.latest_scan_metadata=None
        self.sync_result=None
        self.invalidate_plan_on_change()
        return workpiece

    def remove_workpiece(self,workpiece_id):
        self.scene.remove_workpiece(workpiece_id)
        self.latest_scan_metadata=None
        self.sync_result=None
        self.invalidate_plan_on_change()

    def update_workpiece_pose(self,workpiece_id,T_world_part):
        self.scene.workpieces[workpiece_id].T_world_part=np.asarray(T_world_part,dtype=float).tolist()
        self.latest_scan_metadata=None
        self.sync_result=None
        self.invalidate_plan_on_change()

    def reset_table(self):
        self.scene.reset_table()
        self.sync_result=None
        self.latest_scan_metadata=None
        self.invalidate_plan_on_change()

    def snap_instance_to_workpiece(self,instance_id,workpiece_id):
        instance=self.scene.instances[instance_id]
        workpiece=self.scene.workpieces[workpiece_id]
        if instance.design_hash!=workpiece.design_hash:
            raise ValueError("instance and workpiece designs differ")
        instance.T_world_part=np.asarray(workpiece.T_world_part,dtype=float).tolist()
        instance.workpiece_id=workpiece_id
        self.invalidate_plan_on_change()
        return instance

    def select(self,instance_id): self.scene.select(instance_id)
    def hover(self,instance_id):
        if instance_id is not None and instance_id not in self.scene.instances:raise KeyError(instance_id)
        self.scene.hovered_id=instance_id

    def set_scan_metadata(self,metadata): self.latest_scan_metadata=metadata

    def apply_sync_result(self,instances,result_metadata=None):
        proposed=list(instances)
        ids=[item.id for item in proposed]
        if len(ids)!=len(set(ids)):raise ValueError("duplicate synced instance id")
        if any(item.source!="sync" for item in proposed):raise ValueError("sync results must have source='sync'")
        if any(item.design_hash not in self.scene.designs for item in proposed):
            raise KeyError("sync result references an unknown design")
        manual={key:value for key,value in self.scene.instances.items() if value.source!="sync"}
        combined={**manual,**{item.id:item for item in proposed}}
        if len(combined)!=len(manual)+len(proposed):raise ValueError("synced instance id collides with a manual instance")
        removed=set(self.scene.instances)-set(combined)
        self.scene.instances=combined
        if self.scene.selected_id in removed:self.scene.selected_id=None
        if self.scene.hovered_id in removed:self.scene.hovered_id=None
        self.sync_result={"instances":proposed,"metadata":result_metadata}
        self.invalidate_plan_on_change()

    def update_instance_pose(self,instance_id,T_world_part):
        self.scene.instances[instance_id].T_world_part=np.asarray(T_world_part,dtype=float).tolist()
        self.invalidate_plan_on_change()

    def update_design_paths(self,design_hash,paths):
        self.scene.designs[design_hash].weld_paths=list(paths)
        self.invalidate_plan_on_change()

    def invalidate_plan_on_change(self):
        self.current_plan=None;self.plan_stale=True

    def set_current_plan(self,plan):
        self.current_plan=plan;self.plan_stale=False

    def rebuild_model(self,builder):
        """Build a MuJoCo model using a caller-supplied builder; core stays MuJoCo-free."""
        return builder(self.scene)
