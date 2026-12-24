from pathlib import Path
import pytest
import mujoco
import yaml
from test_sim_scene import four_part_scene
from weldit.sim.scene_builder import build_scene
from weldit.sim.depth_camera import render_depth_cloud, cluster_points
from weldit.app.cloud_selection import detect_point_cloud_parts


@pytest.mark.slow
def test_four_part_depth_cloud_has_four_clusters():
    scene=four_part_scene(); model=build_scene(scene); data=mujoco.MjData(model); mujoco.mj_forward(model,data)
    points,depth=render_depth_cloud(model,data)
    assert depth.shape==(480,640)
    clusters=cluster_points(points,min_height_m=.755,eps_m=.12,min_samples=8)
    assert len(clusters)==4
    config=yaml.safe_load(Path("config/weldit.yaml").read_text(encoding="utf-8"))
    detected=detect_point_cloud_parts(points,scene,config["camera"])
    assert {part.instance_id for part in detected}==set(scene.instances)


@pytest.mark.slow
def test_fixed_second_camera_and_world_frame_fusion():
    scene=four_part_scene();model=build_scene(scene);data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    primary,_=render_depth_cloud(model,data,camera_view="primary")
    second,_=render_depth_cloud(model,data,camera_view="second")
    fused,_=render_depth_cloud(model,data,camera_view="fused")
    assert len(primary)>0 and len(second)>0
    assert len(fused)>max(len(primary),len(second))
    assert abs(len(fused)-(len(primary)+len(second))) <= 0.02*(len(primary)+len(second))
