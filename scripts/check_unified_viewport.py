"""Run a headless smoke and FPS check for the unified four-part viewport."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import mujoco
import pyvista as pv
import vtk
from PySide6.QtWidgets import QApplication

from weldit.app.picking import InstanceActorRegistry
from weldit.app.window import WeldItWindow
from weldit.app.demo_scene import make_demo_scene
from weldit.core.app_state import AppState


def verify_picks(window):
    plotter = pv.Plotter(off_screen=True, window_size=(900, 700))
    registry = InstanceActorRegistry()
    expected = []
    try:
        for instance_id, instance in window.scene.instances.items():
            design = window.scene.designs[instance.design_hash]
            poly = window.viewport._part_polydata(instance.design_hash, design.mesh_path)
            actor = plotter.add_mesh(poly, color="#59768b")
            actor.SetUserMatrix(window.viewport.instance_actors[instance_id].GetUserMatrix())
            registry.register(actor, instance_id)
            expected.append((instance_id, actor))
        center = np.asarray(window.cfg["table"]["center_world_m"], float)
        plotter.camera_position = [(center[0], center[1], center[2] + 2.4),
                                   (center[0], center[1], center[2]), (0, 1, 0)]
        plotter.render()
        picker = vtk.vtkCellPicker()
        picker.SetTolerance(float(window.cfg["ui"].get("picker_tolerance", 0.0005)))
        renderer = plotter.renderer
        latencies = []
        for instance_id, actor in expected:
            bounds = actor.GetBounds()
            target = ((bounds[0] + bounds[1]) / 2,
                      (bounds[2] + bounds[3]) / 2,
                      (bounds[4] + bounds[5]) / 2)
            renderer.SetWorldPoint(*target, 1.0)
            renderer.WorldToDisplay()
            x, y, _ = renderer.GetDisplayPoint()
            for _ in range(12):
                started = time.perf_counter()
                picked = picker.Pick(int(x), int(y), 0, renderer)
                resolved = registry.resolve(picker.GetActor()) if picked else None
                latencies.append((time.perf_counter() - started) * 1000)
                if resolved != instance_id:
                    raise RuntimeError(f"pick at {target} returned {resolved}, expected {instance_id}")
        return float(np.median(latencies)), float(np.percentile(latencies, 95))
    finally:
        plotter.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=float, default=3.0)
    parser.add_argument("--plan", action="store_true",
                        help="plan and scrub the hand-authored T-joint seam")
    args = parser.parse_args()
    app = QApplication.instance() or QApplication(sys.argv)
    window = WeldItWindow(AppState(scene=make_demo_scene()))
    window.show()
    deadline = time.perf_counter() + max(0.2, args.duration)
    while time.perf_counter() < deadline:
        app.processEvents()
        time.sleep(0.002)
    if len(window.viewport.instance_actors) != 4:
        raise RuntimeError(f"expected four part actor groups; got {len(window.viewport.instance_actors)}")
    if len(window.viewport.robot_actors) < 10:
        raise RuntimeError(f"UR visual geometry not loaded: {len(window.viewport.robot_actors)} actors")
    wire_marker_id=mujoco.mj_name2id(
        window.model,mujoco.mjtObj.mjOBJ_GEOM,"wire_tip_marker")
    if wire_marker_id<0 or not any(geom_id==wire_marker_id
                                   for geom_id,_ in window.viewport.robot_actors):
        raise RuntimeError("Wire-tip marker is not present in the visible viewport actors")
    median_ms, p95_ms = verify_picks(window)
    for instance_id in window.scene.instances:
        window.select_instance(instance_id)
        if window.scene.selected_id != instance_id:
            raise RuntimeError(f"click-selection state did not select {instance_id}")
        window._hover_instance(instance_id, median_ms)
        if window.scene.hovered_id != instance_id:
            raise RuntimeError(f"hover state did not mark {instance_id}")
    window.select_instance("t_joint_1")
    if "max distance to surface" not in window.panel.seam_metrics.text():
        raise RuntimeError("Selecting a seam instance did not show the surface-distance readout")
    obstacle_count = len(window.scene.obstacle_instances("t_joint_1"))
    if obstacle_count != 3:
        raise RuntimeError(f"T-joint selection has {obstacle_count} obstacle instances")
    if args.plan:
        window.plan_selected()
        deadline = time.perf_counter() + 90.0
        while window._active_worker is not None and time.perf_counter() < deadline:
            app.processEvents()
            time.sleep(0.002)
        if window._active_worker is not None:
            window.cancel_plan()
            raise RuntimeError("T-joint planner did not finish within 90 seconds")
        if not window.app_state.current_plan:
            raise RuntimeError("planner result was not placed in AppState")
        sequence = window.app_state.current_plan["sequence"]
        if not sequence.success:
            raise RuntimeError(f"T-joint plan failed: {sequence.reason}")
        if not window._playback_samples:
            raise RuntimeError("planner did not produce playback samples")
        readout=window.panel.seam_metrics.text()
        if "wire tip to seam:" not in readout or "contact tip to work:" not in readout:
            raise RuntimeError("Successful planning did not show wire-tip and contact-tip distances")
        window._seek_playback(window._playback_duration_s * 0.5)
        if not (0 < window._playback_time_s < window._playback_duration_s):
            raise RuntimeError("playback scrubber did not seek into the trajectory")
        midpoint = window._playback_time_s
        window._playback_action("play")
        playback_deadline = time.perf_counter() + 0.12
        while time.perf_counter() < playback_deadline:
            app.processEvents()
            time.sleep(0.002)
        window._playback_action("pause")
        if window._playback_time_s <= midpoint:
            raise RuntimeError("Play/Pause did not advance the timed trajectory")
        window._playback_action("stop")
        if window._playback_time_s != 0.0:
            raise RuntimeError("Stop did not return to the start of the trajectory")
        print(f"T-joint plan PASS: {len(sequence.seam_plans[0].waypoints)} waypoints; "
              f"duration={window._playback_duration_s:.3f}s; "
              f"samples={len(window._playback_samples)}; play/pause/stop/scrub PASS")
        print(f"{window.panel.seam_metrics.text()}")
    print(f"viewport FPS={window.measured_fps:.1f}; robot actors={len(window.viewport.robot_actors)}; "
          f"part actors={len(window.viewport.instance_actors)}")
    print(f"4-part VTK hover/click picks: median={median_ms:.3f} ms p95={p95_ms:.3f} ms; "
          "selection and hover state exercised for all four instance ids; planner obstacles=3")
    window.close()
    app.processEvents()


if __name__ == "__main__":
    main()
