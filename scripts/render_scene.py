"""Render the four-part MuJoCo fixture from a reviewable free camera."""
from pathlib import Path
import sys
import mujoco
import yaml
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from tests.test_sim_scene import four_part_scene
from weldit.sim.scene_builder import build_scene

cfg=yaml.safe_load((ROOT/"config"/"weldit.yaml").read_text()); style=cfg["presentation"]
model=build_scene(four_part_scene()); data=mujoco.MjData(model); data.qpos[:]=style["review_joint_angles_rad"]; mujoco.mj_forward(model,data)
options=mujoco.MjvOption(); options.geomgroup[3]=0; options.sitegroup[:]=0
camera=mujoco.MjvCamera(); mujoco.mjv_defaultCamera(camera)
camera.type=mujoco.mjtCamera.mjCAMERA_FREE
camera.lookat[:]=style["camera_target_m"]; camera.distance=style["camera_distance_m"]; camera.azimuth=style["camera_azimuth_deg"]; camera.elevation=style["camera_elevation_deg"]
renderer=mujoco.Renderer(model,height=style["resolution"][1],width=style["resolution"][0])
renderer.update_scene(data,camera=camera,scene_option=options)
out=ROOT/"assets"/"scene_preview.png"; Image.fromarray(renderer.render()).save(out)
print(out)
tcp_id=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SITE,"tcp")
detail=mujoco.MjvCamera(); mujoco.mjv_defaultCamera(detail)
detail.type=mujoco.mjtCamera.mjCAMERA_FREE; detail.lookat[:]=(data.site_xpos[tcp_id]+data.xpos[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,"mig_torch")])/2; detail.distance=.9; detail.azimuth=135; detail.elevation=-20
renderer.update_scene(data,camera=detail,scene_option=options)
detail_out=ROOT/"assets"/"torch_detail.png"; Image.fromarray(renderer.render()).save(detail_out)
print(detail_out)
