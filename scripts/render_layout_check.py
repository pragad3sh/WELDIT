"""Render the final single-part UR10e workcell for visual review."""
from pathlib import Path
import sys

import mujoco
import numpy as np
import trimesh
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from weldit.core.scene import PartDesign, PartInstance, Scene, SimulatedWorkpiece, mesh_hash
from weldit.sim.scene_builder import build_scene


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "weldit.yaml").read_text(encoding="utf-8"))
    part_path = ROOT / "assets" / "parts" / "t_joint.stl"
    digest = mesh_hash(part_path.read_bytes())
    scene = Scene()
    scene.add_design(PartDesign(digest, part_path.relative_to(ROOT).as_posix()))
    T_world_part = np.eye(4)
    T_world_part[:3, 3] = [-0.50, 0.0, cfg["table"]["height_m"]]
    scene.add_workpiece(SimulatedWorkpiece("physical_review_t_joint", digest, T_world_part.tolist()))
    scene.add_instance(PartInstance("review_t_joint", digest, T_world_part.tolist(),
                                    "manual", None, "physical_review_t_joint"))

    model = build_scene(scene)
    data = mujoco.MjData(model)
    data.qpos[:] = cfg["presentation"]["review_joint_angles_rad"]
    mujoco.mj_forward(model, data)
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    options.sitegroup[:] = 0
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [-0.22, 0.0, 1.02]
    camera.distance = 5.0
    camera.azimuth = 132.0
    camera.elevation = -18.0

    width, height = cfg["presentation"]["resolution"]
    renderer = mujoco.Renderer(model, height=height, width=width)
    renderer.update_scene(data, camera=camera, scene_option=options)
    destination = ROOT / "assets" / "layout_check.png"
    Image.fromarray(renderer.render()).save(destination)
    renderer.close()
    print(f"Rendered {destination}")


if __name__ == "__main__":
    main()
