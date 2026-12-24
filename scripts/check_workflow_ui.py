"""Smoke-test startup setup and the four-stage right-side workflow."""
from __future__ import annotations

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import mujoco
import yaml
import vtk
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weldit.app.startup_setup import WorkcellSetupDialog, build_setup_scene
from weldit.app.window import WeldItWindow
from weldit.core.app_state import AppState
from weldit.core.path import SeamPath, SeamWaypoint


def main():
    cfg = yaml.safe_load((ROOT / "config" / "weldit.yaml").read_text(encoding="utf-8"))
    scene = build_setup_scene(ROOT / "assets" / "parts" / "t_joint.stl", "m", 1, cfg)
    assert len(scene.workpieces) == 1 and len(scene.instances) == 0
    design = next(iter(scene.designs.values()))
    assert design.weld_paths == []

    app = QApplication.instance() or QApplication(sys.argv)
    dialog = WorkcellSetupDialog(cfg)
    dialog.start_button.click()
    assert dialog.scene is not None and len(dialog.scene.workpieces) == 1
    assert dialog.result() == dialog.DialogCode.Accepted
    dialog.close()
    window = WeldItWindow(AppState(scene=scene))
    try:
        panel = window.panel
        window.show()
        app.processEvents()
        assert panel.navigation_widget.isVisible()
        assert panel.navigation_widget.parentWidget() is window.right_panel
        assert window.panel_scroll_area.widget() is panel
        assert window.panel_scroll_area.geometry().bottom() < panel.navigation_widget.geometry().top()
        with patch("weldit.app.window.QFileDialog.getOpenFileName", return_value=("", "")) as dialog:
            window.upload_part()
        assert Path(dialog.call_args.args[2]).resolve() == (ROOT / "assets" / "parts").resolve()
        tcp_panel = panel.scan_panel
        tcp_site_id = mujoco.mj_name2id(window.model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        marker_geom_id = mujoco.mj_name2id(window.model, mujoco.mjtObj.mjOBJ_GEOM,
                                           "wire_tip_marker")
        contact_tip_id = mujoco.mj_name2id(window.model, mujoco.mjtObj.mjOBJ_SITE,
                                           "contact_tip")
        nozzle_site_id = mujoco.mj_name2id(window.model, mujoco.mjtObj.mjOBJ_SITE,
                                           "nozzle_end")
        nozzle_geom_id = mujoco.mj_name2id(window.model, mujoco.mjtObj.mjOBJ_GEOM,
                                           "torch_nozzle_collision")
        original_tcp = tcp_panel.tcp_position_local_m()
        tcp_panel.tcp_controls["x"].setValue(original_tcp[0] * 1000.0 + 2.0)
        assert np.isclose(window.model.site_pos[tcp_site_id, 0], original_tcp[0] + .002)
        tcp_axis = np.asarray(cfg["torch"]["tcp_axis_body_local"], float)
        tcp_axis /= np.linalg.norm(tcp_axis)
        expected_contact = window._tcp_position_local_m - cfg["weld"]["wire_stickout_m"] * tcp_axis
        assert np.allclose(window.model.site_pos[contact_tip_id], expected_contact)
        assert np.isclose(np.linalg.norm(window.model.site_pos[tcp_site_id] -
                                         window.model.site_pos[contact_tip_id]),
                          cfg["weld"]["wire_stickout_m"])
        expected_nozzle = window._tcp_position_local_m - cfg["torch"]["nozzle_to_wire_m"] * tcp_axis
        assert np.allclose(window.model.site_pos[nozzle_site_id], expected_nozzle)
        expected_nozzle_center = expected_nozzle - .5 * cfg["torch"]["nozzle_collision_length_m"] * tcp_axis
        assert np.allclose(window.model.geom_pos[nozzle_geom_id], expected_nozzle_center)
        assert np.isclose(window.model.geom_pos[marker_geom_id, 0], original_tcp[0] + .002)
        marker_actor = next(actor for geom_id, actor in window.viewport.robot_actors
                            if geom_id == marker_geom_id)
        marker_matrix = marker_actor.GetUserMatrix()
        marker_world = np.array([marker_matrix.GetElement(i, 3) for i in range(3)])
        assert np.allclose(marker_world, window.viewport.data.geom_xpos[marker_geom_id])
        tcp_panel.tcp_controls["x"].setValue(original_tcp[0] * 1000.0)
        assert panel.reorient_mode.count() == 2
        assert panel.orientation_offset_rpy_deg() == (0.0, 0.0, 0.0)
        panel.reorient_mode.setCurrentIndex(1)
        panel.reorient_controls["rx"].setValue(4.0)
        panel.reorient_controls["ry"].setValue(-2.0)
        panel.reorient_controls["rz"].setValue(1.0)
        assert panel.orientation_offset_rpy_deg() == (4.0, -2.0, 1.0)
        from scipy.spatial.transform import Rotation
        tcp_position, tcp_rotation = window.viewport.data.site_xpos[
            mujoco.mj_name2id(window.model, mujoco.mjtObj.mjOBJ_SITE, "tcp")].copy(), \
            window.viewport.data.site_xmat[
                mujoco.mj_name2id(window.model, mujoco.mjtObj.mjOBJ_SITE, "tcp")].reshape(3, 3).copy()
        window.viewport.set_rotation_gizmo(tcp_position, tcp_rotation, np.eye(3))
        gizmo = window.viewport._rotation_gizmo
        assert gizmo.GetEnabled() == 1
        dragged_rotation = Rotation.from_euler("x", 12.0, degrees=True).as_matrix() @ tcp_rotation
        drag = vtk.vtkTransform()
        drag.RotateX(12.0)
        gizmo.GetRepresentation().SetTransform(drag)
        window.viewport._on_rotation_gizmo(gizmo, "InteractionEvent")
        assert abs(panel.reorient_controls["rx"].value() - 12.0) < 0.2
        assert abs(panel.reorient_controls["ry"].value()) < 0.2
        assert abs(panel.reorient_controls["rz"].value()) < 0.2
        window.viewport.hide_rotation_gizmo()
        assert gizmo.GetEnabled() == 0
        assert panel.current_step == 0 and "RGB-D scan" in panel.step_title.text()
        assert not panel.sketch_button.isEnabled()
        assert not panel.next_button.isEnabled()
        assert not panel.scene_setup.isVisible() and not panel.drawing.isVisible()
        assert window.viewport.view_mode == "workcell"

        window.app_state.set_scan_metadata({"points_world": np.empty((0, 3))})
        window._update_workflow_gate()
        assert panel.next_button.isEnabled()
        design.weld_paths = [SeamPath("workflow-seam", (
            SeamWaypoint((-.02, 0.0, .02), (1, 0, 0), (0, 0, 1)),
            SeamWaypoint((.02, 0.0, .02), (1, 0, 0), (0, 0, 1))))]
        panel.set_step(2)
        assert window.viewport.view_mode == "sync"
        assert window.viewport.robot_frame_axes.GetVisibility()
        assert not window.viewport.robot_frame_axes.GetAxisLabels()
        assert not window.viewport.orientation_axes_actor.GetAxisLabels()
        workpiece = next(iter(scene.workpieces.values()))
        window.viewport.set_point_cloud(np.asarray([[0.0, 0.0, 0.75]]))
        window.viewport.set_candidate_preview(design, np.asarray(workpiece.T_world_part, float))
        assert window.viewport.part_frame_axes.GetVisibility()
        assert not window.viewport.part_frame_axes.GetAxisLabels()
        assert len(window.viewport.preview_path_actors) == 1
        panel.set_step(3)
        assert window.viewport.view_mode == "workcell"
        panel.reorient_mode.setCurrentIndex(1)
        p_tcp, R_tcp = window.viewport.data.site_xpos[
            mujoco.mj_name2id(window.model, mujoco.mjtObj.mjOBJ_SITE, "tcp")].copy(), \
            window.viewport.data.site_xmat[
                mujoco.mj_name2id(window.model, mujoco.mjtObj.mjOBJ_SITE, "tcp")].reshape(3, 3).copy()
        window.viewport.set_rotation_gizmo(p_tcp, R_tcp, np.eye(3))
        window._playback_samples = [{"time_s": 0.0, "q": window.data.qpos.copy()},
                                    {"time_s": 1.0, "q": window.data.qpos.copy()}]
        window._playback_duration_s = 1.0
        window._validate_current_plan = lambda: (True, "valid")
        window._set_playback_time = lambda _time: None
        window._playback_action("play")
        assert window.viewport._rotation_gizmo.GetEnabled() == 0
        window._playback_action("pause")
        assert window.viewport._rotation_gizmo.GetEnabled() == 1
        window._playback_action("play")
        assert window.viewport._rotation_gizmo.GetEnabled() == 0
        window._playback_action("stop")
        assert window.viewport._rotation_gizmo.GetEnabled() == 1
        print("workflow UI PASS: fixed navigation; upload folder; live TCP control; "
              "scan/CAD gates; reorientation gizmo drag and playback hide/restore")
    finally:
        window.close()
        app.processEvents()


if __name__ == "__main__":
    main()
