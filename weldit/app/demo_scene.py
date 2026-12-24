"""Small four-instance scene used by the first UI demo."""
from pathlib import Path
import numpy as np

from weldit.core.scene import PartDesign, PartInstance, Scene, SimulatedWorkpiece, mesh_hash

ROOT=Path(__file__).resolve().parents[2]


def make_demo_scene():
    scene=Scene()
    for name,count in (("t_joint",3),("l_bracket",1)):
        mesh_path=ROOT/"assets"/"parts"/f"{name}.stl"
        digest=mesh_hash(mesh_path.read_bytes())
        scene.add_design(PartDesign(digest,mesh_path.relative_to(ROOT).as_posix()))
        for index in range(count):
            T_world_part=np.eye(4)
            T_world_part[:3,3]=([-0.85+index*.35,0,.75] if name=="t_joint" else [-.45,-.26,.75])
            instance_id=f"{name}_{index}"
            workpiece_id=f"physical_{instance_id}"
            scene.add_workpiece(SimulatedWorkpiece(workpiece_id,digest,T_world_part.tolist()))
            scene.add_instance(PartInstance(instance_id,digest,T_world_part.tolist(),
                                            "manual",None,workpiece_id))
    return scene


def make_single_part_scene():
    """The live workcell has one independently placed T-joint."""
    scene=Scene()
    mesh_path=ROOT/"assets"/"parts"/"t_joint.stl"
    digest=mesh_hash(mesh_path.read_bytes())
    scene.add_design(PartDesign(digest,mesh_path.relative_to(ROOT).as_posix()))
    T_world_part=np.eye(4)
    T_world_part[:3,3]=[-.35,0,.75]
    scene.add_workpiece(SimulatedWorkpiece("physical_t_joint_0",digest,T_world_part.tolist()))
    scene.add_instance(PartInstance("t_joint_0",digest,T_world_part.tolist(),
                                    "manual",None,"physical_t_joint_0"))
    return scene
