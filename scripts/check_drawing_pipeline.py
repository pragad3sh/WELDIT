"""Exercise a surface-drawn seam through JSON, planning and playback."""
from __future__ import annotations

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import trimesh
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weldit.app.demo_scene import make_single_part_scene
from weldit.app.window import WeldItWindow
from weldit.core.app_state import AppState
from weldit.core.path import SeamPath
from weldit.core.scene import Scene
from weldit.core.surface import seam_surface_distances


def _wait(app, predicate, seconds, label):
    deadline = time.perf_counter()+seconds
    while not predicate() and time.perf_counter() < deadline:
        app.processEvents()
        time.sleep(.002)
    if not predicate():
        raise RuntimeError(f"timed out waiting for {label}")


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    window = WeldItWindow(AppState(scene=make_single_part_scene()))
    try:
        instance = window.scene.instances["t_joint_0"]
        window.select_instance(instance.id)
        design = window.scene.designs[instance.design_hash]
        document = window._path_documents[design.mesh_hash]
        document.replace([])
        window.app_state.update_design_paths(design.mesh_hash, [])
        window._refresh_drawing_panel(instance.id)

        mesh = window._design_mesh(design)
        points_part = [np.array([.02, -.015, .02]), np.array([.02, .015, .02])]
        T_world_part = np.asarray(instance.T_world_part, float)
        window._start_drawing("line")
        for point_part in points_part:
            _surface, _distance, face = trimesh.proximity.closest_point_naive(
                mesh, point_part[None, :])
            point_world = T_world_part[:3, :3]@point_part+T_world_part[:3, 3]
            window._handle_surface_pick("draw", {
                "instance_id": instance.id,
                "point_world": point_world,
                "face_id": int(face[0]),
            })
        paths = [path if isinstance(path, SeamPath) else SeamPath.from_dict(path)
                 for path in design.weld_paths]
        if len(paths) != 1:
            raise RuntimeError(f"surface draw produced {len(paths)} paths, expected one; "
                               f"panel says: {window.panel.drawing.status.text()}")
        path = paths[0]
        surface_error_mm = float(np.max(seam_surface_distances(
            mesh, path, T_world_part)))*1000.0
        if surface_error_mm > .5:
            raise RuntimeError(f"drawn seam is {surface_error_mm:.3f} mm from the CAD surface")

        window.panel.drawing.layer_name.setText("root")
        window._apply_path_edit("set_layer", {"a": 0, "b": 0, "c": 0, "mirror_plane": "yz"})
        path = document.paths[0]
        if path.layer != "root":
            raise RuntimeError("layer edit did not update the selected seam")
        window._apply_path_edit("copy", {"a": 10, "b": 0, "c": 0, "mirror_plane": "yz"})
        if len(document.paths) != 2 or document.paths[0].id == document.paths[1].id:
            raise RuntimeError("copy did not create a second seam with a unique id")
        window._undo_path_edit()
        if len(document.paths) != 1:
            raise RuntimeError("undo did not remove the copied seam")
        window._redo_path_edit()
        if len(document.paths) != 2:
            raise RuntimeError("redo did not restore the copied seam")
        window._delete_path(document.paths[1].id)
        if len(document.paths) != 1:
            raise RuntimeError("delete did not remove the selected copy")
        window._selected_path_id = document.paths[0].id
        window._refresh_drawing_panel(instance.id)

        with TemporaryDirectory(dir=ROOT/"assets", prefix="drawing-pipeline-") as temp:
            saved = Path(temp)/"drawn-scene.json"
            window.scene.save(saved)
            loaded = Scene.load(saved)
            restored = SeamPath.from_dict(loaded.designs[design.mesh_hash].weld_paths[0].to_dict())
            if restored.to_dict() != path.to_dict():
                raise RuntimeError("drawn path did not survive Scene JSON save/load")

        window.plan_selected()
        _wait(app, lambda: window._active_worker is None, 90.0, "planner")
        plan_state = window.app_state.current_plan
        if not plan_state or not plan_state["sequence"].success:
            raise RuntimeError("drawn seam did not plan: " + window.panel.validation.text())
        plan = plan_state["sequence"].seam_plans[0]
        if not plan.trajectory:
            raise RuntimeError("planner returned no timed trajectory for the drawn path")
        window.weld_selected()
        _wait(app, lambda: window._playback_started_at is None, 45.0, "Weld playback")
        if window._playback_time_s < window._playback_duration_s-.02:
            raise RuntimeError("Weld playback stopped before the trajectory end")
        print("surface line draw=PASS; layer edit=PASS; copy/undo/redo/delete=PASS; "
              "Scene JSON round-trip=PASS; planner=PASS; Weld playback=PASS")
        print(f"path waypoints={len(path.waypoints)} surface max={surface_error_mm:.9f} mm; "
              f"trajectory samples={len(plan.trajectory)} duration={window._playback_duration_s:.3f} s")
        print(f"path layer={path.layer}; path panel='{window.panel.drawing.status.text()}'")
    finally:
        window.close()
        app.processEvents()


if __name__ == "__main__":
    main()

