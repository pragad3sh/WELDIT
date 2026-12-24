"""Gate camera registration across parts, orientation, occlusion, and manual choice."""
from pathlib import Path
import sys
import numpy as np
import trimesh
import mujoco
import yaml
from scipy.spatial.transform import Rotation
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest
from PySide6.QtCore import Qt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from weldit.core.registration import register_part
from weldit.core.scene import Scene,PartDesign,PartInstance,SimulatedWorkpiece,mesh_hash
from weldit.app.demo_scene import make_single_part_scene
from weldit.app.window import create_window
from weldit.sim.scene_builder import build_scene
from weldit.sim.depth_camera import capture_rgbd

cfg=yaml.safe_load((ROOT/"config"/"weldit.yaml").read_text(encoding="utf-8"))
rcfg=dict(cfg["registration"],camera_position_world_m=cfg["camera"]["position_world_m"])
meshes={n:trimesh.load(ROOT/"assets"/"parts"/f"{n}.stl",force="mesh") for n in
        ("t_joint","l_bracket","box_hole","symmetric_disk","notched_boss_plate")}
meshes["foreground_occluder"]=trimesh.load(ROOT/"assets"/"parts"/"foreground_occluder.stl",force="mesh")
for occluder_name in ("foreground_occluder_moderate","foreground_occluder_severe"):
    meshes[occluder_name]=trimesh.load(ROOT/"assets"/"parts"/(occluder_name+".stl"),force="mesh")


def scan(mesh_name,xyz=( -.35,0,0),rpy=(0,0,0),sparse_fraction=None,spatial_crop=None,foreground_occluder=False):
    scene=Scene(); mesh=meshes[mesh_name]
    path=ROOT/"assets"/"parts"/f"{mesh_name}.stl"; digest=mesh_hash(path.read_bytes())
    scene.add_design(PartDesign(digest,path.relative_to(ROOT).as_posix()))
    T=np.eye(4); T[:3,:3]=Rotation.from_euler("xyz",rpy,degrees=True).as_matrix()
    rotated=(T[:3,:3]@mesh.vertices.T).T
    T[:3,3]=[xyz[0],xyz[1],cfg["table"]["height_m"]-rotated[:,2].min()]
    scene.add_workpiece(SimulatedWorkpiece("physical_fixture",digest,T.tolist()))
    scene.add_instance(PartInstance("fixture",digest,T.tolist(),"manual",None,"physical_fixture"))
    if foreground_occluder:
        clutter_name="foreground_occluder_moderate" if foreground_occluder=="moderate" else "foreground_occluder_severe"
        clutter_path=ROOT/"assets"/"parts"/(clutter_name+".stl")
        clutter_hash=mesh_hash(clutter_path.read_bytes())
        scene.add_design(PartDesign(clutter_hash,clutter_path.relative_to(ROOT).as_posix()))
        clutter_mesh=meshes[clutter_name]
        T_world_clutter=np.eye(4)
        T_world_clutter[:3,3]=[-.61,-.24,cfg["table"]["height_m"]-clutter_mesh.bounds[0,2]]
        scene.add_workpiece(SimulatedWorkpiece("unrecognized_foreground",clutter_hash,
                                               T_world_clutter.tolist()))
    model=build_scene(scene); data=mujoco.MjData(model); mujoco.mj_forward(model,data)
    _,depth,points=capture_rgbd(model,data)
    coverage_mask=None
    if sparse_fraction:
        rng=np.random.default_rng(9)
        points=points[rng.choice(len(points),int(len(points)*sparse_fraction),replace=False)]
    if spatial_crop is not None:
        from weldit.sim.depth_camera import unproject_depth
        world_pixels=unproject_depth(model,data,depth)
        point_cut=float(np.quantile(points[:,0],spatial_crop))
        coverage_mask=world_pixels[...,0]<point_cut
        points=points[points[:,0]<point_cut]
        depth=np.array(depth,copy=True)
        depth[~coverage_mask]=np.nan
    camera_id=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_CAMERA,"depth_top")
    match_cfg=dict(cfg["registration"],
        camera_position_world_m=np.asarray(data.cam_xpos[camera_id]).tolist(),
        camera_rotation_world=np.asarray(data.cam_xmat[camera_id]).reshape(3,3),
        camera_fovy_deg=float(model.cam_fovy[camera_id]),depth_image=depth,
        camera_coverage_mask=coverage_mask)
    return points,T,match_cfg


def pose_error(a,b):
    angle=np.rad2deg(np.arccos(np.clip((np.trace(a[:3,:3]@b[:3,:3].T)-1)/2,-1,1)))
    return np.linalg.norm(a[:3,3]-b[:3,3]),angle


def main():
    observations={}
    for name,xyz,rpy,crop in [
        ("t_joint",(-.35,0,0),(0,0,0),False),
        ("t_joint",(-.45,.08,24),(18,-12,24),False),
        ("t_joint",(-.43,-.08,51),(10,17,51),.30),
        ("l_bracket",(-.35,0,0),(0,0,0),False),
        ("symmetric_disk",(-.35,0,0),(0,0,0),False),
        ("notched_boss_plate",(-.35,0,0),(0,0,0),False)]:
        points,truth,match_cfg=scan(name,xyz,rpy,crop)
        result=register_part(meshes[name],points,.75,match_cfg)
        assert result.status=="FOUND",(name,result.status,result.reason,len(points))
        assert result.overlap_fraction>=.30
        errors=[pose_error(candidate,truth) for candidate in result.candidate_poses]
        if name=="symmetric_disk":
            # Its CAD geometry has continuous yaw symmetry; compare the disk
            # axis and translation rather than an unobservable yaw angle.
            axis_errors=[np.rad2deg(np.arccos(np.clip(abs(np.dot(candidate[:3,2],truth[:3,2])),-1,1)))
                         for candidate in result.candidate_poses]
            index=min(range(len(errors)),key=lambda i:errors[i][0]+axis_errors[i]/1000)
            trans,angle=errors[index][0],axis_errors[index]
        else:
            trans,angle=min(errors,key=lambda item:item[0]+item[1]/1000)
        assert trans<.015 and angle<12,(name,trans,angle,len(result.candidate_poses))
        observations[name]=(points,result,truth,match_cfg)
        density="full" if not crop else f"{crop:.0%} density"
        print(f"{name} rpy={rpy} scan={density} points={len(points)} cloud={result.overlap_fraction:.2f} visible_model={result.model_support_fraction:.2f} candidates={len(result.candidate_poses)} pose_err={trans*1000:.1f}mm/{angle:.1f}deg")
    t_points=observations["t_joint"][0]
    t_cfg=observations["t_joint"][3]
    for wrong in ("l_bracket","box_hole","symmetric_disk","notched_boss_plate"):
        rejected=register_part(meshes[wrong],t_points,.75,t_cfg)
        assert rejected.status=="NOT_FOUND",(wrong,rejected.status,rejected.overlap_fraction)
    empty=register_part(meshes["t_joint"],np.empty((0,3)),.75,rcfg)
    assert empty.status=="NOT_FOUND"
    symmetric=observations["symmetric_disk"][1]
    assert len(symmetric.candidate_poses)>=2, len(symmetric.candidate_poses)

    partial_points,partial_truth,partial_cfg=scan(
        "t_joint",(-.43,-.08,51),(10,17,51),spatial_crop=.30)
    partial=register_part(meshes["t_joint"],partial_points,.75,partial_cfg)
    assert partial.status=="FOUND",(partial.status,partial.reason,len(partial_points))
    assert partial.overlap_fraction>=.30 and len(partial.candidate_poses)>=2
    partial_errors=[pose_error(pose,partial_truth) for pose in partial.candidate_poses]
    partial_trans,partial_angle=min(partial_errors,key=lambda item:item[0]+item[1]/1000)
    assert partial_trans<.015 and partial_angle<12,(partial_trans,partial_angle)
    wrong_partial=register_part(meshes["notched_boss_plate"],partial_points,.75,partial_cfg)
    assert wrong_partial.status=="NOT_FOUND",(wrong_partial.status,wrong_partial.overlap_fraction,wrong_partial.model_support_fraction)
    print(f"spatial crop points={len(partial_points)} cloud={partial.overlap_fraction:.2f} visible_model={partial.model_support_fraction:.2f} alternatives={len(partial.candidate_poses)} pose_err={partial_trans*1000:.1f}mm/{partial_angle:.1f}deg; wrong notched part rejected")

    clutter_points,clutter_truth,clutter_cfg=scan(
        "t_joint",(-.43,-.08,51),(10,17,51),foreground_occluder="moderate")
    occluded=register_part(meshes["t_joint"],clutter_points,.75,clutter_cfg)
    assert occluded.status=="FOUND",(occluded.status,occluded.reason,len(clutter_points))
    clutter_errors=[pose_error(pose,clutter_truth) for pose in occluded.candidate_poses]
    clutter_trans,clutter_angle=min(clutter_errors,key=lambda item:item[0]+item[1]/1000)
    assert clutter_trans<.015 and clutter_angle<12,(clutter_trans,clutter_angle)
    wrong_clutter=register_part(meshes["notched_boss_plate"],clutter_points,.75,clutter_cfg)
    assert wrong_clutter.status=="NOT_FOUND",(wrong_clutter.status,wrong_clutter.reason)
    print(f"moderate foreground clutter points={len(clutter_points)}: found, pose_err={clutter_trans*1000:.1f}mm/{clutter_angle:.1f}deg; wrong model rejected")
    severe_points,_,severe_cfg=scan(
        "t_joint",(-.43,-.08,51),(10,17,51),foreground_occluder="severe")
    severe=register_part(meshes["t_joint"],severe_points,.75,severe_cfg)
    assert severe.status=="NOT_FOUND",(severe.status,severe.reason,severe.overlap_fraction)
    severe_wrong=register_part(meshes["notched_boss_plate"],severe_points,.75,severe_cfg)
    assert severe_wrong.status=="NOT_FOUND",(severe_wrong.status,severe_wrong.reason)
    print(f"severe foreground clutter points={len(severe_points)}: safely rejected instead of guessing")

    app=QApplication.instance() or QApplication(sys.argv)
    ui=create_window(); ui.show(); app.processEvents()
    ui.uploaded_design=PartDesign("manual","assets/parts/t_joint.stl")
    ui.scan_points=np.empty((0,3)); ui.scan_captured=True
    ui.last_depth=np.full((16,16),np.nan)
    ui.match_uploaded_model()
    assert "Part not found" in ui.match_label.text()
    assert ui.pose_controls["x"].isEnabled()
    before=ui.registration.T_world_part.copy()
    ui.pose_controls["x"].setValue(ui.pose_controls["x"].value()+5)
    assert abs(ui.registration.T_world_part[0,3]-before[0,3]-.005)<1e-8
    ui.apply_manual_pose()
    manual=ui.matched_scene.instances["camera_match_0"]
    assert manual.source=="manual" and abs(manual.T_world_part[0][3]-ui.registration.T_world_part[0,3])<1e-8
    ui.scan_points=t_points
    ui.registration=observations["t_joint"][1]
    ui.registration.T_world_part=observations["t_joint"][1].T_world_part
    ui.registration.candidate_poses=observations["symmetric_disk"][1].candidate_poses
    ui.alternative_pose_button.setEnabled(True)
    QTest.mouseClick(ui.alternative_pose_button,Qt.MouseButton.LeftButton)
    first=ui.candidate_index
    QTest.mouseClick(ui.alternative_pose_button,Qt.MouseButton.LeftButton)
    assert ui.candidate_index==(first+1)%len(ui.registration.candidate_poses)
    ui.registration_window.close()
    ui.close()
    app.quit()
    print("PASS wrong-part/empty rejection, manual pose edit and apply, candidate cycling")


if __name__=="__main__": main()

