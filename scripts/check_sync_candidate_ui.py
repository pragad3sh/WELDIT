"""Exercise candidate preview, explicit Accept and one-click manual placement."""
from __future__ import annotations

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys
from pathlib import Path
import numpy as np
import trimesh
import yaml
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval_design_margin_a8 import _plain_and_notched, run_case
from scripts.eval_registration import camera_basis, make_scan
from weldit.app.demo_scene import ROOT as APP_ROOT
from weldit.app.window import WeldItWindow
from weldit.core.app_state import AppState
from weldit.core.scene import PartDesign, Scene, mesh_hash


def main():
    cfg = yaml.safe_load((ROOT / "config" / "weldit.yaml").read_text(encoding="utf-8"))
    matches, _, _ = run_case()
    if not matches or not matches[0].candidates:
        raise RuntimeError("The paired plate/notch matcher case returned no candidates")
    scene = Scene()
    for name in ("a8_plain_plate", "a8_notched_plate"):
        path = ROOT / "assets" / "parts" / f"{name}.stl"
        scene.add_design(PartDesign(mesh_hash(path.read_bytes()), path.relative_to(ROOT).as_posix()))
    app = QApplication.instance() or QApplication(sys.argv)
    window = WeldItWindow(AppState(scene=scene))
    window.show()
    app.processEvents()

    plain, _ = _plain_and_notched()
    T_world_part = np.eye(4)
    T_world_part[:3, 3] = [-0.50, 0.0, cfg["table"]["height_m"]]
    camera, camera_rotation = camera_basis(cfg)
    points, _, _ = make_scan(plain, T_world_part, cfg,
                             np.random.default_rng(202608), cfg["camera"]["noise_std_m"])
    window.viewport.set_point_cloud(points)
    window.viewport.set_layer("cloud", True)

    cluster_match = matches[0]
    records = []
    for design_match in cluster_match.candidates:
        for pose_index, pose in enumerate(design_match.registration.ranked_pose_candidates):
            design = scene.designs[design_match.design_id]
            records.append({
                "cluster_index": cluster_match.cluster_index,
                "design_hash": design_match.design_id,
                "pose_index": pose_index,
                "T_world_part": pose.T_world_part.copy(),
                "design_score": design_match.score,
                "pose_score": pose.score,
                "missing": pose.missing_visible_surface_fraction,
                "empty": pose.scan_empty_space_fraction,
                "symmetric_equivalent": pose.symmetric_equivalent,
                "symmetric_equivalent_of": pose.symmetric_equivalent_of,
                "has_symmetric_equivalents": pose.has_symmetric_equivalents,
                "result_status": cluster_match.status,
                "low_score": design_match.score < cfg["registration"]["candidate_low_score_threshold"],
                "label": (f"{design.mesh_path} · score {design_match.score:.3f} · "
                          f"missing {pose.missing_visible_surface_fraction:.1%} · "
                          f"empty {pose.scan_empty_space_fraction:.1%}"),
            })
    records.sort(key=lambda item: -item["design_score"])
    window.match_candidates = records
    window.panel.set_candidates(records, "Real plate/notch matcher candidates; Accept is explicit.")
    window._candidate_selected(0)
    if window.viewport.preview_actor is None:
        raise RuntimeError("Candidate did not produce a ghost mesh overlay")
    if len(records) > 1:
        window.panel.next_candidate.click()
        if window.panel.candidate_list.currentRow() != 1:
            raise RuntimeError("Next did not advance the ranked candidate list")
        window.panel.previous_candidate.click()
        if window.panel.candidate_list.currentRow() != 0:
            raise RuntimeError("Previous did not restore the first ranked candidate")
    low_score = records[0]["low_score"]
    records[0]["low_score"] = True
    window._candidate_selected(0)
    if "Best score is low" not in window.panel.candidate_status.text():
        raise RuntimeError("Candidate panel did not warn about a low best score")
    records[0]["low_score"] = low_score
    window._candidate_selected(0)
    window.panel.accept_button.click()
    synced = next((item for item in window.scene.instances.values() if item.source == "sync"), None)
    if synced is None:
        raise RuntimeError("Accept did not add a sync instance through AppState")

    window.uploaded_design_hash = next(iter(scene.designs))
    window.panel.set_candidates([], "Part not found. Manual placement is available.")
    window.panel.manual_button.click()
    manual = [item for item in window.scene.instances.values() if item.source == "manual"]
    if not manual:
        raise RuntimeError("One-click manual placement did not create a manual instance")
    print(f"candidate overlay, Next/Previous, low-score warning PASS; Accept button created "
          f"source=sync ({synced.id[:12]}); no-candidate Manual placement button created "
          f"source=manual ({manual[-1].id[:12]})")
    window.close()
    app.processEvents()


if __name__ == "__main__":
    main()
