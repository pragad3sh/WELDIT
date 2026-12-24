import numpy as np
import trimesh
import pytest
from weldit.core.scene import PartDesign, PartInstance, Scene, SimulatedWorkpiece, mesh_hash
from weldit.sim.scene_builder import build_scene
from weldit.sim.kinematics import solve_ik, collision_report
from weldit.core.torch_frames import torch_rotation_part_tcp


def four_part_scene():
    scene=Scene()
    for name,count in (("t_joint",3),("l_bracket",1)):
        path=f"assets/parts/{name}.stl"; digest=mesh_hash(open(path,"rb").read())
        scene.add_design(PartDesign(digest,path))
        for index in range(count):
            T=np.eye(4); T[:3,3]=([-0.85+index*.35,0,.75] if name=="t_joint" else [-.25,.2,.75])
            instance_id=f"{name}_{index}"
            workpiece_id=f"physical_{instance_id}"
            scene.add_workpiece(SimulatedWorkpiece(workpiece_id,digest,T.tolist()))
            scene.add_instance(PartInstance(instance_id,digest,T.tolist(),"manual",None,workpiece_id))
    return scene


@pytest.mark.slow
def test_four_part_contacts_are_instance_labeled_and_removable():
    scene=four_part_scene(); model=build_scene(scene)
    # True overlap: both the CoACD decomposition and one-hull proxy report t_joint_1.
    q_overlap=solve_ik(model,[-.475,0,.775],seed=np.zeros(model.nq))
    assert q_overlap is not None
    overlap_hits=[hit for hit in collision_report(model,q_overlap) if hit["workpiece_id"]=="physical_t_joint_1"]
    assert overlap_hits and all(hit["kind"]=="workpiece" for hit in overlap_hits)
    assert all(len(hit["position_world"])==3 and hit["distance_m"]<=0.0
               for hit in overlap_hits)
    hull_model=build_scene(scene,part_collision_mode="single_hull")
    hull_overlap=[hit for hit in collision_report(hull_model,q_overlap) if hit["workpiece_id"]=="physical_t_joint_1"]
    assert hull_overlap
    # Concave T notch: at this TCP/roll, the hull-filled wedge contacts torch shaft,
    # while the decomposed boxes leave the physically empty corner clear.
    R_notch=torch_rotation_part_tcp([0,1,0],[0,0,1],roll_rad=np.pi/2)
    q_notch=solve_ik(model,[-.465,0,.800],R_notch,seed=np.zeros(model.nq))
    assert q_notch is not None
    coacd_notch=[hit for hit in collision_report(model,q_notch) if hit["workpiece_id"]=="physical_t_joint_1"]
    hull_notch=[hit for hit in collision_report(hull_model,q_notch) if hit["workpiece_id"]=="physical_t_joint_1"]
    assert not coacd_notch
    assert hull_notch
    assert any(name.startswith("torch_") for hit in hull_notch for name in (hit["geom1"],hit["geom2"]))
    t_mesh=trimesh.load("assets/parts/t_joint.stl",force="mesh")
    assert t_mesh.convex_hull.volume > 2*t_mesh.volume
    q_clear=solve_ik(model,[-.8,.35,1.1],seed=np.zeros(model.nq))
    assert q_clear is not None
    assert not any(hit["kind"]=="workpiece" for hit in collision_report(model,q_clear))
    import mujoco
    before=sum(1 for i in range(model.ngeom) if (name:=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,i) or "").startswith("workpiece_physical_t_joint_1_"))
    scene.remove_workpiece("physical_t_joint_1")
    smaller=build_scene(scene)
    after=sum(1 for i in range(smaller.ngeom) if (name:=mujoco.mj_id2name(smaller,mujoco.mjtObj.mjOBJ_GEOM,i) or "").startswith("workpiece_physical_t_joint_1_"))
    assert before-after == 2


@pytest.mark.slow
def test_scene_builder_uses_physical_workpiece_for_camera_and_collision_not_instance_pose():
    import mujoco

    path = "assets/parts/t_joint.stl"
    digest = mesh_hash(open(path, "rb").read())
    scene = Scene()
    scene.add_design(PartDesign(digest, path, name="T joint"))
    T_true = np.eye(4)
    T_true[:3, 3] = [-0.5, 0.0, 0.75]
    workpiece = SimulatedWorkpiece("physical_1", digest, T_true.tolist())
    scene.add_workpiece(workpiece)
    T_believed = T_true.copy()
    T_believed[0, 3] += 0.02
    scene.add_instance(PartInstance("belief_1", digest, T_believed.tolist(),
                                    "sync", 0.9, workpiece.id))

    model = build_scene(scene)
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, index) or ""
             for index in range(model.ngeom)]
    assert any(name.startswith("workpiece_physical_1_") for name in names)
    assert not any(name.startswith("part_belief_1_") for name in names)



