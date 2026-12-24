"""Capture and save the four-part depth camera fixture."""
from pathlib import Path
import sys
import numpy as np
import mujoco
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from tests.test_sim_scene import four_part_scene
from weldit.sim.scene_builder import build_scene
from weldit.sim.depth_camera import render_depth_cloud,cluster_points

model=build_scene(four_part_scene()); data=mujoco.MjData(model); mujoco.mj_forward(model,data)
points,depth=render_depth_cloud(model,data)
clusters=cluster_points(points,min_height_m=.755,eps_m=.12,min_samples=8)
if len(clusters)!=4: raise RuntimeError(f"expected four part clusters, got {len(clusters)}")
selected=np.concatenate(clusters)
out=ROOT/"assets"/"sample_point_cloud.npz"
np.savez_compressed(out,points_world=selected,depth_m=depth)
print(f"saved {len(selected)} points in {len(clusters)} clusters to {out}")
