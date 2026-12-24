"""Rasterize a 4-part MuJoCo cell through VTK and measure frame rate."""
from __future__ import annotations

import argparse
import os
os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")

import sys
import time
from pathlib import Path
import mujoco
import numpy as np
import pyvista as pv
import trimesh
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from weldit.app.demo_scene import make_demo_scene
from weldit.app.viewport import _faces_to_pyvista, _matrix4, _world_pose, mujoco_geom_polydata
from weldit.sim.scene_builder import build_scene


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--output", type=Path, default=ROOT / "assets" / "unified_viewport_check.png")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / "config" / "weldit.yaml").read_text(encoding="utf-8"))
    scene = make_demo_scene()
    model = build_scene(scene, ROOT / "config" / "weldit.yaml")
    data = mujoco.MjData(model)
    data.qpos[:6] = cfg["presentation"]["review_joint_angles_rad"]
    mujoco.mj_forward(model, data)
    plotter = pv.Plotter(off_screen=True, window_size=(1280, 800))
    plotter.set_background("#e6edf2", top="#b8c7d1")
    plotter.enable_lightkit()
    robot_actors = []
    scene_colors = cfg["ui"].get("viewport_scene_colors", {})
    lighting = cfg["ui"].get("viewport_lighting", {})
    for geom_id in range(model.ngeom):
        if int(model.geom_group[geom_id]) in (2, 3):
            continue
        poly = mujoco_geom_polydata(model, geom_id)
        material_id = int(model.geom_matid[geom_id])
        rgba = (np.asarray(model.mat_rgba[material_id], float)
                if material_id >= 0 else np.asarray(model.geom_rgba[geom_id], float))
        geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        color_key = "table_leg" if geom_name.startswith("table_leg_") else geom_name
        if color_key in scene_colors:
            rgba = np.r_[np.asarray(scene_colors[color_key], float), rgba[3]]
        actor = plotter.add_mesh(poly, color=tuple(np.clip(rgba[:3], 0, 1)),
            opacity=float(rgba[3]), smooth_shading=poly.n_cells > 100,
            ambient=float(lighting.get("ambient", 0.38)),
            diffuse=float(lighting.get("diffuse", 0.62)),
            specular=float(lighting.get("specular", 0.16)),
            pickable=False, user_matrix=_matrix4(_world_pose(
                data.geom_xpos[geom_id], data.geom_xmat[geom_id])))
        if int(model.geom_group[geom_id]) == 1:
            robot_actors.append((geom_id, actor))
    for instance in scene.instances.values():
        design = scene.designs[instance.design_hash]
        mesh = trimesh.load(ROOT / design.mesh_path, force="mesh", process=False)
        poly = pv.PolyData(np.asarray(mesh.vertices, float), _faces_to_pyvista(mesh.faces))
        plotter.add_mesh(poly, color=tuple(cfg["ui"].get("instance_color_rgb", [0.36, 0.60, 0.70])), smooth_shading=True,
            user_matrix=_matrix4(np.asarray(instance.T_world_part, float)), pickable=False)
    plotter.add_axes(color="#26343f")
    camera = cfg["camera"]
    camera_position = np.asarray(camera["position_world_m"], float)
    camera_target = np.asarray(camera["target_world_m"], float)
    forward = camera_target - camera_position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0., 0., 1.]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    depth = float(np.linalg.norm(camera_target - camera_position))
    half_height = depth * np.tan(np.deg2rad(float(camera["fovy_deg"])) / 2)
    half_width = half_height * camera["resolution"][0] / camera["resolution"][1]
    corners = np.asarray([camera_target + sx * half_width * right + sy * half_height * up
                          for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    frustum_lines = []
    for index in range(4):
        frustum_lines.extend((camera_position, corners[index], corners[index], corners[(index + 1) % 4]))
    plotter.add_lines(np.asarray(frustum_lines),
        color=tuple(cfg["ui"].get("camera_frustum_color_rgb", [0.62, 0.74, 0.80])),
        width=float(cfg["ui"].get("camera_frustum_line_width", 1.0)), connected=False)
    table_center = np.asarray(cfg["table"]["center_world_m"], float)
    base = np.asarray(cfg["robot"]["base_pose_world"], float)
    target = np.array([(table_center[0] + base[0]) * 0.5,
                       (table_center[1] + base[1]) * 0.5,
                       float(cfg["table"]["height_m"]) + 0.55])
    plotter.camera_position = [target + np.array([3.0, -3.45, 2.52]), target, (0, 0, 1)]
    plotter.render()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plotter.screenshot(str(args.output), return_img=False)

    base = data.qpos[:6].copy()
    frames = max(1, int(args.frames))
    for warmup in range(20):
        data.qpos[:6] = base
        data.qpos[0] += 0.04 * np.sin(2 * np.pi * warmup / 20)
        mujoco.mj_forward(model, data)
        for geom_id, actor in robot_actors:
            actor.SetUserMatrix(_matrix4(_world_pose(
                data.geom_xpos[geom_id], data.geom_xmat[geom_id])))
        plotter.camera.Azimuth(0.2)
        plotter.render()
    rates = []
    for repeat in range(5):
        start = time.perf_counter()
        for frame in range(frames):
            phase = repeat * frames + frame
            data.qpos[:6] = base
            data.qpos[0] += 0.04 * np.sin(2 * np.pi * phase / (5 * frames))
            mujoco.mj_forward(model, data)
            for geom_id, actor in robot_actors:
                actor.SetUserMatrix(_matrix4(_world_pose(
                    data.geom_xpos[geom_id], data.geom_xmat[geom_id])))
            plotter.camera.Azimuth(0.2)
            plotter.render()
        rates.append(frames / (time.perf_counter() - start))
    print(f"VTK raster FPS median={np.median(rates):.1f} at 1280x800; "
          f"5 batches range={min(rates):.1f}–{max(rates):.1f}; frames/batch={frames}; "
          f"UR visual actors={len(robot_actors)}; part actors={len(scene.instances)}")
    print(f"Preview: {args.output}")
    plotter.close()


if __name__ == "__main__":
    main()
