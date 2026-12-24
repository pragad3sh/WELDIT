"""Exercise empty start, simulated workpieces, RGB-D matching and weld playback."""
from __future__ import annotations

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys
import time
from pathlib import Path

import numpy as np
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weldit.app.window import WeldItWindow
from weldit.core.cad_import import import_part
from weldit.core.surface import seam_surface_distances


def _pump_until(app, predicate, timeout_s, label):
    deadline = time.perf_counter() + timeout_s
    while not predicate() and time.perf_counter() < deadline:
        app.processEvents()
        time.sleep(0.002)
    if not predicate():
        raise RuntimeError(f"Timed out waiting for {label}")


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    window = WeldItWindow()
    try:
        if window.scene.workpieces or window.scene.instances:
            raise RuntimeError("Clean start is not empty")
        if window.panel.scene_setup.snap_ground_truth.isChecked():
            raise RuntimeError("Ground-truth pose snapping must default off")

        design, extents = import_part(ROOT / "assets" / "parts" / "t_joint.stl", ROOT, "m")
        window.app_state.add_design(design)
        window.uploaded_design_hash = design.mesh_hash
        if not window._attach_named_demo_path(design):
            raise RuntimeError("Uploaded T-joint did not receive its hand-authored demo seam")
        window.panel.scene_setup.set_designs(window._design_choices(), design.mesh_hash)
        window.panel.scene_setup.x_mm.setValue(-500.0)
        window.panel.scene_setup.y_mm.setValue(0.0)
        window.panel.scene_setup.yaw_deg.setValue(0.0)
        window.panel.scene_setup.copy_count.setValue(3)
        window.panel.scene_setup.stable_rest.setChecked(False)
        window.add_workpieces_from_setup()
        if len(window.scene.workpieces) != 3 or window.scene.instances:
            raise RuntimeError("Scene setup did not add three physical workpieces without instances")
        workpiece_id = next(iter(window.scene.workpieces))
        actor = window.viewport.workpiece_actors[workpiece_id]
        if not actor.GetPickable() or window.viewport.instance_registry.resolve(actor) is not None:
            raise RuntimeError("Unmatched workpiece should be hoverable but not an instance pick")
        window._hover_workpiece(workpiece_id, 0.1)
        if "no instance · not weldable" not in window.panel.selection_status.text():
            raise RuntimeError("Unmatched workpiece status did not say it cannot be welded")
        window._click_workpiece(workpiece_id)
        if window.scene.selected_id is not None:
            raise RuntimeError("Clicking an unmatched workpiece selected an instance")

        window.capture_scan()
        if window.app_state.latest_scan_metadata is None:
            raise RuntimeError("Scan metadata was not recorded")
        window.match_catalog()
        if not window.latest_matches:
            raise RuntimeError(window.panel.candidate_status.text())
        candidates_by_cluster = {}
        for index, record in enumerate(window.match_candidates):
            if record["design_hash"] != design.mesh_hash:
                continue
            previous = candidates_by_cluster.get(record["cluster_index"])
            rank = (record["design_score"], record["pose_score"])
            if previous is None or rank > previous[0]:
                candidates_by_cluster[record["cluster_index"]] = (rank, index)
        if len(candidates_by_cluster) != 3:
            raise RuntimeError(f"Expected three scan clusters with candidates; got {len(candidates_by_cluster)}")

        window.panel.scene_setup.snap_ground_truth.setChecked(True)
        for _, candidate_index in sorted(candidates_by_cluster.values()):
            window.panel.candidate_list.setCurrentRow(candidate_index)
            window.panel.accept_button.click()
            app.processEvents()
        if len(window.scene.instances) != 3:
            raise RuntimeError(f"Accept did not create three instances: {len(window.scene.instances)}")
        if len({instance.workpiece_id for instance in window.scene.instances.values()}) != 3:
            raise RuntimeError("Accepted instances were not associated one-to-one with workpieces")

        instance = min(window.scene.instances.values(), key=lambda item: abs(
            np.asarray(window.scene.workpieces[item.workpiece_id].T_world_part)[1, 3]))
        window.select_instance(instance.id)
        window.plan_selected()
        _pump_until(app, lambda: window._active_worker is None, 120.0, "planner worker")
        plan_state = window.app_state.current_plan
        if not plan_state or not plan_state["sequence"].success:
            reason = window.panel.validation.text()
            raise RuntimeError(f"Selected instance did not plan: {reason}")
        sequence = plan_state["sequence"]
        seam = window.scene.designs[instance.design_hash].weld_paths[0]
        distances_m = seam_surface_distances(
            window._design_mesh(window.scene.designs[instance.design_hash]), seam,
            np.asarray(instance.T_world_part, float))
        max_surface_mm = float(np.max(distances_m)) * 1000
        planned_waypoints=sequence.seam_plans[0].waypoints
        max_wire_tip_mm=max(w.wire_tip_to_seam_m for w in planned_waypoints)*1000
        max_contact_tip_mm=max(w.contact_tip_to_work_m for w in planned_waypoints)*1000
        min_nozzle_clearance_mm=min(w.nozzle_clearance_m for w in planned_waypoints)*1000
        readout=window.panel.seam_metrics.text()
        if "wire tip to seam:" not in readout or "contact tip to work:" not in readout:
            raise RuntimeError(f"Missing torch distance readouts: {readout}")

        window.panel.speed.setValue(4.0)
        window.panel.weld_button.click()
        if window._playback_started_at is None:
            raise RuntimeError("Validated Weld action did not start timed playback")
        _pump_until(app, lambda: window._playback_started_at is None, 30.0, "timed Weld playback")
        validation_text = window.panel.validation.text()
        if "Playback stopped on contact" in validation_text:
            raise RuntimeError(validation_text)
        if window._playback_time_s < window._playback_duration_s - 0.02:
            raise RuntimeError(f"Playback stopped early at {window._playback_time_s:.3f} s")
        if max_surface_mm > float(window.cfg["ui"]["seam_surface_tolerance_m"]) * 1000:
            raise RuntimeError(f"Seam surface error {max_surface_mm:.6f} mm exceeds tolerance")

        print(f"empty start PASS; imported {design.name} extents_mm={(extents * 1000).round(1).tolist()}")
        print(f"workpieces={len(window.scene.workpieces)} scan_points="
              f"{window.app_state.latest_scan_metadata['point_count']} clusters={len(window.latest_matches)} "
              f"accepted_instances={len(window.scene.instances)}")
        print(f"selected={instance.id[:12]} plan_waypoints="
              f"{len(sequence.seam_plans[0].waypoints)} playback_samples={len(window._playback_samples)} "
              f"duration_s={window._playback_duration_s:.3f} weld_playback=completed")
        print(f"max seam distance to surface={max_surface_mm:.9f} mm; "
              f"wire tip to seam={max_wire_tip_mm:.3f} mm; "
              f"contact tip to work={max_contact_tip_mm:.3f} mm; "
              f"nozzle clearance={min_nozzle_clearance_mm:.3f} mm; panel='{readout}'")
    finally:
        window.close()
        app.processEvents()


if __name__ == "__main__":
    main()
