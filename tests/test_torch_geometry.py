import numpy as np
import yaml
import mujoco

from weldit.core.scene import Scene
from weldit.sim.kinematics import site_pose
from weldit.sim.scene_builder import build_scene


def test_torch_markers_and_functional_points_are_distinct_and_configured():
    with open("config/weldit.yaml",encoding="utf-8") as source:
        cfg=yaml.safe_load(source)
    model=build_scene(Scene())
    q=np.zeros(model.nq)
    p_wire,R_world_tcp=site_pose(model,q,"tcp")
    p_contact,_=site_pose(model,q,"contact_tip")
    p_nozzle,_=site_pose(model,q,"nozzle_end")
    assert np.isclose(np.linalg.norm(p_wire-p_contact),.016,atol=2e-6)
    nozzle_to_wire = float(np.linalg.norm(p_wire-p_nozzle))
    assert np.isclose(nozzle_to_wire,cfg["torch"]["nozzle_to_wire_m"],atol=2e-6)
    assert np.allclose((p_wire-p_nozzle)/nozzle_to_wire,R_world_tcp[:,2],atol=1e-8)
    assert np.allclose(np.linalg.norm(R_world_tcp[:,2]),1.0,atol=1e-9)
    marker_id=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,"wire_tip_marker")
    nozzle_id=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,"torch_nozzle_collision")
    assert marker_id>=0 and nozzle_id>=0
    assert model.geom_contype[marker_id]==0 and model.geom_conaffinity[marker_id]==0
    assert model.geom_type[nozzle_id]==mujoco.mjtGeom.mjGEOM_CYLINDER
    for site_name,config_key in (("tcp","wire_tip_local_m"),
                                 ("contact_tip","contact_tip_local_m"),
                                 ("nozzle_end","nozzle_end_local_m")):
        site_id=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SITE,site_name)
        assert np.allclose(model.site_pos[site_id],cfg["torch"][config_key],atol=1e-9)


def test_default_ctwd_is_arc_plus_contact_tip_to_wire_stickout():
    with open("config/weldit.yaml",encoding="utf-8") as source:
        cfg=yaml.safe_load(source)
    weld=cfg["weld"]
    assert np.isclose(weld["ctwd_m"],weld["arc_length_m"]+weld["wire_stickout_m"])
    assert weld["arc_length_range_m"]==[0.0,0.003]


def test_torch_mount_seats_on_wrist_flange_face():
    with open("config/weldit.yaml",encoding="utf-8") as source:
        cfg=yaml.safe_load(source)
    model=build_scene(Scene())
    wrist_id=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,"wrist_3_link")
    torch_id=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,"mig_torch")
    assert model.body_parentid[torch_id]==wrist_id
    assert np.allclose(model.body_pos[torch_id],cfg["torch"]["mount_pos_m"])
    R_body_torch=np.empty((3,3))
    mujoco.mju_quat2Mat(R_body_torch.reshape(-1),model.body_quat[torch_id])
    assert np.allclose(R_body_torch[:,2],[0.0,1.0,0.0],atol=1e-9)
    flange_id=next(i for i in range(model.ngeom)
                   if model.geom_bodyid[i]==wrist_id
                   and model.geom_type[i]==mujoco.mjtGeom.mjGEOM_CYLINDER)
    flange_axis=np.empty((3,3))
    mujoco.mju_quat2Mat(flange_axis.reshape(-1),model.geom_quat[flange_id])
    flange_front=model.geom_pos[flange_id]+flange_axis[:,2]*model.geom_size[flange_id,1]
    assert np.allclose(model.body_pos[torch_id],flange_front,atol=1e-9)
