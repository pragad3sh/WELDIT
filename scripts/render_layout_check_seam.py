"""Render the robot at its first planned T-joint seam waypoint."""
from pathlib import Path
import sys

import mujoco
import numpy as np
import yaml
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from weldit.core.path import SeamPath,SeamWaypoint
from weldit.core.scene import PartDesign,PartInstance,Scene,SimulatedWorkpiece,mesh_hash
from weldit.sim.planner import plan_seam
from weldit.sim.scene_builder import build_scene


def main():
    cfg=yaml.safe_load((ROOT/"config"/"weldit.yaml").read_text(encoding="utf-8"))
    mesh_path=ROOT/"assets"/"parts"/"t_joint.stl"
    digest=mesh_hash(mesh_path.read_bytes())
    scene=Scene();scene.add_design(PartDesign(digest,mesh_path.relative_to(ROOT).as_posix()))
    T_world_part=np.eye(4);T_world_part[:3,3]=[-.50,0.,cfg["table"]["height_m"]]
    scene.add_workpiece(SimulatedWorkpiece("physical_seam_review_t",digest,T_world_part.tolist()))
    instance=PartInstance("seam_review_t",digest,T_world_part.tolist(),"manual",None,"physical_seam_review_t")
    scene.add_instance(instance)
    model=build_scene(scene)
    seam=SeamPath("review_t_fillet",tuple(SeamWaypoint((.02,y,.02),(0,1,0),(1,0,0),(0,0,1))
        for y in (-.015,0.,.015)))
    plan=plan_seam(model,seam,instance.T_world_part,cfg["weld"],cfg["planner"])
    if not plan.success: raise RuntimeError(f"seam render plan failed: {plan.reason}")
    data=mujoco.MjData(model);data.qpos[:]=plan.waypoints[0].q;mujoco.mj_forward(model,data)
    options=mujoco.MjvOption();options.geomgroup[3]=0;options.sitegroup[:]=0
    camera=mujoco.MjvCamera();mujoco.mjv_defaultCamera(camera)
    camera.type=mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:]=[-.48,0.,.84];camera.distance=1.95;camera.azimuth=90.;camera.elevation=-28.
    width,height=cfg["presentation"]["resolution"]
    renderer=mujoco.Renderer(model,height=height,width=width)
    renderer.update_scene(data,camera=camera,scene_option=options)
    out=ROOT/"assets"/"layout_check_seam.png"
    Image.fromarray(renderer.render()).save(out);renderer.close()
    detail_renderer=mujoco.Renderer(model,height=height,width=width)
    detail_camera=mujoco.MjvCamera();mujoco.mjv_defaultCamera(detail_camera)
    detail_camera.type=mujoco.mjtCamera.mjCAMERA_FREE
    detail_camera.lookat[:]=plan.waypoints[1].p_world_tcp
    detail_camera.distance=.55;detail_camera.azimuth=90.;detail_camera.elevation=-18.
    detail_renderer.update_scene(data,camera=detail_camera,scene_option=options)
    detail_out=ROOT/"assets"/"torch_geometry_detail.png"
    Image.fromarray(detail_renderer.render()).save(detail_out);detail_renderer.close()
    print(f"Rendered {out} and {detail_out}; planning time={plan.computation_time_s:.3f}s; TCP={plan.waypoints[0].p_world_tcp}")


if __name__=="__main__":main()
