"""AppState-owned WeldIt workcell, sync and weld playback window."""
from __future__ import annotations

from pathlib import Path
import json
import re
import time
from collections import deque
from uuid import uuid4

import mujoco
import numpy as np
import trimesh
import yaml
from scipy.spatial.transform import Rotation
from PySide6.QtCore import QObject, QRunnable, QSignalBlocker, QThreadPool, QTimer, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QInputDialog, QMainWindow,
                               QScrollArea, QSplitter, QVBoxLayout, QWidget)

from weldit.core.app_state import AppState
from weldit.core.cad_import import import_part
from weldit.core.path import SeamPath
from weldit.core.path_edit import (PathDocument, copy_path, extend_path, fillet_path,
                                  mirror_path, offset_path, rotate_path, translate_path,
                                  trim_path)
from weldit.core.path_geometry import (arc_path, circle_path, edge_trace_path, line_path,
                                       polyline_path, rectangle_path, spline_path)
from weldit.core.registration import match_all_designs
from weldit.core.scene import PartDesign, Scene
from weldit.core.surface import seam_surface_distances
from weldit.core.snaps import snap_point
from weldit.core.workpiece_placement import validate_workpiece_placement, workpiece_pose, world_mesh_bounds
from weldit.sim.depth_camera import capture_rgbd, table_pixel_mask, unproject_depth
from weldit.sim.kinematics import collision_report, site_pose, tcp_pose
from weldit.sim.planner_async import PlanExecutor
from weldit.sim.planner import preview_seam_start
from weldit.sim.scene_builder import build_scene
from .depth_display import depth_grayscale
from .cad_editor import CadEditor
from .demo_scene import ROOT, make_demo_scene
from .path_tool import seam_from_surface_points
from .side_panel import SidePanel
from .viewport import SceneViewport


def design_name(design: PartDesign) -> str:
    return (design.name or Path(design.mesh_path).stem).replace("_", " ").title()


def _design_path(design: PartDesign):
    return ROOT / Path(design.mesh_path)


class _PlanSignals(QObject):
    progress = Signal(object)
    finished = Signal(object)
    failed = Signal(str)


class _PlanWorker(QRunnable):
    """Run the existing PlanExecutor sequence API from Qt's worker pool."""
    def __init__(self, model, seams_with_poses, weld_cfg, planner_cfg, orientation_offset_rpy_deg):
        super().__init__()
        self.model = model
        self.seams_with_poses = seams_with_poses
        self.weld_cfg = weld_cfg
        self.planner_cfg = planner_cfg
        self.orientation_offset_rpy_deg = tuple(orientation_offset_rpy_deg)
        self.signals = _PlanSignals()
        self.job = None
        self.cancel_before_submit = False

    def cancel(self):
        if self.job is None:
            self.cancel_before_submit = True
        else:
            self.job.cancel()

    def run(self):
        try:
            with PlanExecutor(max_workers=1) as executor:
                self.job = executor.submit_sequence(
                    self.model, self.seams_with_poses, self.weld_cfg, self.planner_cfg,
                    progress_callback=self.signals.progress.emit,
                    orientation_offset_rpy_deg=self.orientation_offset_rpy_deg)
                if self.cancel_before_submit:
                    self.job.cancel()
                result = self.job.result()
            self.signals.finished.emit(result)
        except Exception as error:
            self.signals.failed.emit(f"{type(error).__name__}: {error}")


class WeldItWindow(QMainWindow):
    def __init__(self, state: AppState | Scene | None = None,
                 config_path: Path | None = None):
        super().__init__()
        self.setWindowTitle("WeldIt — Unified workcell")
        self.resize(1580, 960)
        self.config_path = Path(config_path or ROOT / "config" / "weldit.yaml")
        self.cfg = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        if isinstance(state, AppState):
            self.app_state = state
        elif isinstance(state, Scene):
            self.app_state = AppState(scene=state)
        else:
            self.app_state = AppState(scene=Scene())
        self.model = self.app_state.rebuild_model(
            lambda scene: build_scene(scene, self.config_path))
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:6] = self.cfg["presentation"]["review_joint_angles_rad"]
        mujoco.mj_forward(self.model, self.data)

        outer = QWidget(self)
        self.setCentralWidget(outer)
        layout = QHBoxLayout(outer)
        splitter = QSplitter(outer)
        self.viewport = SceneViewport(self.model, self.app_state.scene, self.cfg, splitter)
        self.panel = SidePanel(self.cfg, splitter)
        right_panel = QWidget(splitter)
        self.right_panel = right_panel
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)
        scroll = QScrollArea(right_panel)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(355)
        scroll.setMaximumWidth(420)
        self.panel_scroll_area = scroll
        scroll.setWidget(self.panel)
        right_panel.setMinimumWidth(355)
        right_panel.setMaximumWidth(420)
        right_layout.addWidget(scroll, 1)
        right_layout.addWidget(self.panel.navigation_widget, 0)
        splitter.addWidget(self.viewport)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        layout.addWidget(splitter)

        self.uploaded_design_hash: str | None = None
        self._surface_mesh_cache: dict[str, trimesh.Trimesh] = {}
        self._cad_editors: dict[str, CadEditor] = {}
        self.match_candidates: list[dict] = []
        self.latest_matches = []
        self._active_worker: _PlanWorker | None = None
        self._playback_samples: list[dict] = []
        self._playback_duration_s = 0.0
        self._playback_time_s = 0.0
        self._playback_speed = float(self.cfg["ui"].get("playback_speed_default", 1.0))
        self._tcp_position_local_m = np.asarray(self.cfg["torch"]["wire_tip_local_m"], float)
        self._playback_started_at = None
        self._playback_start_offset = 0.0
        self._playback_timer = QTimer(self)
        self._playback_timer.setInterval(16)
        self._playback_timer.timeout.connect(self._advance_playback)
        self._frame_times = deque(maxlen=120)
        self.measured_fps = 0.0
        self._fps_report_time = time.perf_counter()
        self._status_context = "No instance selected"
        self._path_documents: dict[str, PathDocument] = {}
        self._drawing_tool: str | None = None
        self._drawing_points: list[np.ndarray] = []
        self._drawing_normals: list[np.ndarray] = []
        self._selected_path_id: str | None = None
        self._sketch_planes: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._drawing_settings = self.panel.drawing.settings()

        self._connect_controls()
        project_menu = self.menuBar().addMenu("Project")
        load_paths = QAction("Load paths from JSON…", self)
        load_paths.triggered.connect(self.load_paths_from_json)
        project_menu.addAction(load_paths)
        self._refresh_instance_list()
        self._update_workflow_gate()
        self.viewport.update_robot_pose(self.data.qpos[:6])
        self.viewport.set_path_actors(self.app_state.scene, None)
        self.render_timer = QTimer(self)
        self.render_timer.setInterval(int(self.cfg["ui"].get("viewport_frame_interval_ms", 16)))
        self.render_timer.timeout.connect(self._render_tick)
        self.render_timer.start()

    @property
    def scene(self):
        """Read-only convenience view; mutable scene state lives in AppState."""
        return self.app_state.scene

    def _connect_controls(self):
        self.panel.upload_requested.connect(self.upload_part)
        self.panel.sketch_requested.connect(self.open_cad_editor)
        self.panel.scan_panel.capture_requested.connect(self.capture_scan)
        self.panel.match_requested.connect(self.match_catalog)
        self.panel.candidate_selected.connect(self._candidate_selected)
        self.panel.candidate_accept_requested.connect(self.accept_candidate)
        self.panel.manual_place_requested.connect(self.manual_place)
        self.panel.pose_changed.connect(self._candidate_pose_changed)
        self.panel.instance_selected.connect(self.select_instance)
        setup = self.panel.scene_setup
        setup.design_changed.connect(self._setup_design_changed)
        setup.add_requested.connect(self.add_workpieces_from_setup)
        setup.random_requested.connect(self.add_random_workpiece)
        setup.delete_requested.connect(self.delete_selected_workpiece)
        setup.reset_requested.connect(self.reset_table)
        self.panel.plan_requested.connect(self.plan_selected)
        self.panel.cancel_requested.connect(self.cancel_plan)
        self.panel.weld_requested.connect(self.weld_selected)
        self.panel.playback_requested.connect(self._playback_action)
        self.panel.playback_seek.connect(self._seek_playback)
        self.panel.playback_speed_changed.connect(self._set_playback_speed)
        self.panel.ghost_changed.connect(self._set_ghost)
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.timeout.connect(self._advance_orientation_preview)
        self._preview_key = self._preview_roll = self._preview_q = None
        self.panel.orientation_changed.connect(self._orientation_settings_changed)
        self.viewport.gizmo_rotation_changed.connect(self._gizmo_rotation_changed)
        self.panel.scan_panel.tcp_position_changed.connect(self._set_tcp_position_live)
        self.panel.scan_panel.tcp_save_requested.connect(self._save_tcp_position_default)
        self.panel.view_preset_requested.connect(self.viewport.view_preset)
        self.panel.layer_changed.connect(self.viewport.set_layer)
        self.panel.next_requested.connect(self._next_workflow_step)
        self.panel.previous_requested.connect(self._previous_workflow_step)
        self.panel.step_changed.connect(self._workflow_step_changed)
        drawing = self.panel.drawing
        drawing.draw_started.connect(self._start_drawing)
        drawing.draw_finished.connect(self._finish_drawing)
        drawing.draw_cancelled.connect(self._cancel_drawing)
        drawing.set_plane_requested.connect(self._begin_plane_pick)
        drawing.numeric_point_requested.connect(self._add_numeric_draw_point)
        drawing.undo_requested.connect(self._undo_path_edit)
        drawing.redo_requested.connect(self._redo_path_edit)
        drawing.edit_requested.connect(self._apply_path_edit)
        drawing.delete_requested.connect(self._delete_path)
        drawing.path_selected.connect(self._select_path)
        drawing.grid_changed.connect(self._update_sketch_grid)
        drawing.settings_changed.connect(self._drawing_settings_changed)
        drawing.layer_visibility_changed.connect(self.viewport.set_path_layer)
        self.viewport.surface_picked.connect(self._handle_surface_pick)

    def _workflow_step_changed(self, step: int):
        self._preview_timer.stop()
        self.viewport.set_view_mode("sync" if int(step) == 2 else "workcell")
        if int(step) != 3:
            self.viewport.hide_rotation_gizmo()

    def _update_workflow_gate(self):
        step = int(self.panel.current_step)
        if step == 0:
            ready = self.app_state.latest_scan_metadata is not None
        elif step == 1:
            design = self.scene.designs.get(self.uploaded_design_hash)
            ready = bool(design and any(
                path.enabled if isinstance(path, SeamPath) else bool(path.get("enabled", True))
                for path in design.weld_paths))
        elif step == 2:
            ready = bool(self.scene.instances)
        else:
            ready = False
        self.panel.set_next_enabled(ready)

    def _next_workflow_step(self):
        step = int(self.panel.current_step)
        if step == 0 and self.app_state.latest_scan_metadata is None:
            self.panel.set_feedback("Capture the RGB-D scan before continuing.", True)
            return
        if step == 1:
            design = self.scene.designs.get(self.uploaded_design_hash)
            if design is None:
                self.panel.set_feedback("Upload the CAD part before continuing.", True)
                return
            if not design.weld_paths:
                self.panel.set_feedback("Draw at least one seam in CAD Sketch before Sync.", True)
                return
        if step == 2 and not self.scene.instances:
            self.panel.set_feedback("Accept a sync candidate before planning.", True)
            return
        if step < 3:
            self.panel.set_step(step + 1)
            self._update_workflow_gate()

    def _previous_workflow_step(self):
        if self.panel.current_step > 0:
            self.panel.set_step(self.panel.current_step - 1)
            self._update_workflow_gate()

    def upload_part(self):
        initial_dir = ROOT / "assets" / "parts"
        filename, _ = QFileDialog.getOpenFileName(
            self, "Upload part model", str(initial_dir), "Part models (*.stl *.step *.stp)")
        if not filename:
            return
        source = Path(filename)
        units = self.cfg["cad"]["default_stl_units"]
        if source.suffix.lower() == ".stl":
            units, accepted = QInputDialog.getItem(
                self, "STL units", "Coordinates in this STL are in", ["m", "mm"],
                0 if units == "m" else 1, False)
            if not accepted:
                return
        try:
            design, extents = import_part(
                source, ROOT, units, self.cfg["parts"]["min_size_m"],
                self.cfg["parts"]["max_size_m"])
        except Exception as error:
            self.panel.set_feedback(f"Could not upload part: {error}", True)
            return
        design = self.scene.designs.get(design.mesh_hash, design)
        self.app_state.add_design(design)
        self.uploaded_design_hash = design.mesh_hash
        self.panel.sketch_button.setEnabled(True)
        self.panel.upload_status.setText(f"{source.name} · " +
            " · ".join(f"{value * 1000:.1f} mm" for value in extents))
        self.panel.set_feedback("Part uploaded. Open CAD Sketch and draw the weld seam.")
        self._refresh_instance_list()
        self._update_workflow_gate()

    def open_cad_editor(self):
        design_hash = (self.uploaded_design_hash or
                       (self.scene.instances[self.scene.selected_id].design_hash
                        if self.scene.selected_id in self.scene.instances else None) or
                       self.panel.scene_setup.selected_design_hash())
        if design_hash not in self.scene.designs:
            self.panel.set_feedback("Upload an STL or STEP design before opening CAD Sketch.", True)
            return
        existing = self._cad_editors.get(design_hash)
        if existing is not None and existing.isVisible():
            existing.raise_();existing.activateWindow();return
        design = self.scene.designs[design_hash]
        editor = CadEditor(design, self._design_mesh(design), self.cfg, self)
        editor.paths_changed.connect(self._cad_paths_changed)
        self._cad_editors[design_hash] = editor
        editor.show()

    def _cad_paths_changed(self, design_hash, paths):
        self.app_state.update_design_paths(design_hash, paths)
        self._path_documents.pop(design_hash, None)
        self._selected_path_id = None
        self._refresh_drawing_panel()
        self._update_seam_surface_metrics(self.scene.selected_id)
        self.panel.set_plan_controls(False, False)
        self.panel.set_validation("Sketch changed. Plan again before welding.")
        if self.panel.current_step == 1:
            self.panel.set_feedback(f"Seam saved · {len(paths)} path(s).")
        self._update_workflow_gate()

    def _attach_named_demo_path(self, design):
        path_file = ROOT / "assets" / "paths" / "demo_seams.json"
        entries = json.loads(path_file.read_text(encoding="utf-8"))
        normalized_entries = {"".join(char for char in key.lower() if char.isalnum()): value
                              for key, value in entries.items()}
        key = "".join(char for char in (design.name or "").lower() if char.isalnum())
        if key not in normalized_entries:
            return False
        self.app_state.update_design_paths(
            design.mesh_hash, [SeamPath.from_dict(value) for value in normalized_entries[key]])
        return True

    def load_paths_from_json(self):
        filename, _ = QFileDialog.getOpenFileName(
            self, "Load hand-authored weld paths", str(ROOT / "assets" / "paths"),
            "JSON files (*.json)")
        if not filename:
            return
        try:
            entries = json.loads(Path(filename).read_text(encoding="utf-8"))
            if not isinstance(entries, dict):
                raise ValueError("Path JSON must map design names to path arrays")
            normalized_entries = {"".join(char for char in key.lower() if char.isalnum()): value
                                  for key, value in entries.items()}
            loaded = 0
            for design in self.scene.designs.values():
                mesh_name = design.name or Path(design.mesh_path).stem
                key = "".join(char for char in mesh_name.lower() if char.isalnum())
                if key in normalized_entries:
                    paths = [SeamPath.from_dict(value) for value in normalized_entries[key]]
                    self.app_state.update_design_paths(design.mesh_hash, paths)
                    self._path_documents.pop(design.mesh_hash, None)
                    loaded += len(paths)
            if not loaded:
                raise ValueError("No path key matched a design in the current scene")
            self.panel.set_plan_controls(False, False)
            self.panel.set_validation(f"Loaded {loaded} seam path(s) from {Path(filename).name}.")
            self._selected_path_id = None
            self._refresh_drawing_panel()
        except Exception as error:
            self.panel.set_feedback(f"Could not load seam JSON: {error}", True)

    def _manual_default_pose(self, design: PartDesign):
        mesh = trimesh.load(_design_path(design), force="mesh", process=False)
        table_center = np.asarray(self.cfg["table"]["center_world_m"], float)
        T = np.eye(4)
        T[:2, 3] = table_center[:2] - np.mean(mesh.bounds[:, :2], axis=0)
        T[2, 3] = float(self.cfg["table"]["height_m"]) - float(mesh.bounds[0, 2])
        return T

    def capture_scan(self):
        try:
            rgb, depth, points = capture_rgbd(self.model, self.data, self.config_path)
        except Exception as error:
            self.panel.set_feedback(f"RGB-D scan failed: {error}", True)
            return
        world_pixels = unproject_depth(self.model, self.data, depth)
        mask = table_pixel_mask(world_pixels, self.cfg)
        gray, near, far = depth_grayscale(
            depth, mask, float(self.cfg["camera"].get("depth_display_margin_m", 0.008)))
        self.app_state.set_scan_metadata({
            "rgb": rgb, "depth": depth, "points_world": points,
            "camera_view": "primary", "point_count": int(len(points)),
        })
        self.viewport.set_point_cloud(points)
        self.viewport.set_layer("cloud", True)
        self.panel.scan_panel.set_scan(rgb, gray, len(points), near, far)
        self.panel.candidate_status.setText("Scan updated. Match it against the catalog.")
        self.panel.set_candidates([], "No candidate list for this scan yet.")
        self.latest_matches = []
        self.match_candidates = []
        np.savez_compressed(ROOT / "assets" / "single_part_rgbd.npz",
                            rgb=rgb, depth=depth, points_world=points)
        self.panel.set_feedback(f"RGB-D scan captured · {len(points):,} points.")
        self._update_workflow_gate()

    def match_catalog(self):
        metadata = self.app_state.latest_scan_metadata
        if metadata is None:
            self.panel.set_feedback("Capture a scan before Sync.", True)
            return
        if self.uploaded_design_hash not in self.scene.designs:
            self.panel.set_feedback("Upload the CAD part before Sync.", True)
            return
        meshes = {self.uploaded_design_hash: trimesh.load(
            _design_path(self.scene.designs[self.uploaded_design_hash]),
            force="mesh", process=False)}
        camera_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "depth_top")
        registration_cfg = dict(self.cfg["registration"])
        registration_cfg.update(
            camera_position_world_m=np.asarray(self.data.cam_xpos[camera_id], float),
            camera_rotation_world=np.asarray(self.data.cam_xmat[camera_id], float).reshape(3, 3),
            camera_fovy_deg=float(self.model.cam_fovy[camera_id]),
            camera_resolution=tuple(self.cfg["camera"]["resolution"]),
            depth_image=metadata["depth"])
        try:
            results = match_all_designs(
                meshes, metadata["points_world"], self.cfg["table"]["height_m"],
                registration_cfg)
        except Exception as error:
            self.panel.set_feedback(f"Sync failed: {error}", True)
            return
        self.latest_matches = results
        self.app_state.sync_result = {"matches": results, "scan_point_count": len(metadata["points_world"])}
        records = []
        status_counts = {status: sum(result.status == status for result in results)
                         for status in ("FOUND", "AMBIGUOUS", "AMBIGUOUS_POSE", "NOT_FOUND")}
        for result in results:
            for design_match in result.candidates:
                registration = design_match.registration
                ranked = registration.ranked_pose_candidates
                if not ranked and registration.T_world_part is not None:
                    ranked = [type("Pose", (), {
                        "T_world_part": registration.T_world_part,
                        "score": registration.identity_score,
                        "missing_visible_surface_fraction": registration.missing_visible_surface_fraction,
                        "scan_empty_space_fraction": registration.scan_empty_space_fraction,
                        "symmetric_equivalent": False,
                        "symmetric_equivalent_of": None,
                        "has_symmetric_equivalents": False,
                    })()]
                for pose_index, pose in enumerate(ranked):
                    design = self.scene.designs[design_match.design_id]
                    low_score = design_match.score < float(
                        self.cfg["registration"].get("candidate_low_score_threshold", 0.60))
                    symmetric = bool(pose.symmetric_equivalent or pose.has_symmetric_equivalents)
                    tags = []
                    if symmetric:
                        tags.append("symmetric alternatives")
                    if result.status in {"AMBIGUOUS", "AMBIGUOUS_POSE"}:
                        tags.append(result.status)
                    if low_score:
                        tags.append("LOW SCORE")
                    label = (f"Cluster {result.cluster_index + 1} · {design_name(design)} · "
                             f"score {design_match.score:.3f} · missing "
                             f"{pose.missing_visible_surface_fraction:.1%} · empty "
                             f"{pose.scan_empty_space_fraction:.1%}")
                    if tags:
                        label += " · " + ", ".join(tags)
                    records.append({
                        "cluster_index": result.cluster_index,
                        "design_hash": design_match.design_id,
                        "pose_index": pose_index,
                        "T_world_part": np.asarray(pose.T_world_part, float).copy(),
                        "design_score": float(design_match.score),
                        "pose_score": float(pose.score),
                        "missing": float(pose.missing_visible_surface_fraction),
                        "empty": float(pose.scan_empty_space_fraction),
                        "symmetric_equivalent": bool(pose.symmetric_equivalent),
                        "symmetric_equivalent_of": pose.symmetric_equivalent_of,
                        "has_symmetric_equivalents": bool(pose.has_symmetric_equivalents),
                        "result_status": result.status,
                        "low_score": low_score,
                        "label": label,
                    })
        records.sort(key=lambda item: (-item["design_score"],
                                       -item["pose_score"], item["cluster_index"]))
        self.match_candidates = records
        statuses = ", ".join(f"{key} {value}" for key, value in status_counts.items() if value)
        if not records:
            summary = "No candidate found for this scan. Check the part and scan, then Sync again."
        else:
            summary = f"{len(records)} ranked pose candidates · {statuses}. Review and Accept explicitly."
        self.panel.set_candidates(records, summary)
        if records:
            self._candidate_selected(0)
        else:
            self.viewport.clear_candidate_preview()

        # Unmatched clusters stay visible in gray and cannot be selected for welding.
        unknown = []
        cluster_count = len(results)
        from weldit.sim.depth_camera import cluster_points
        clusters = cluster_points(metadata["points_world"], eps_m=float(
            self.cfg["registration"]["cluster_eps_m"]), min_samples=int(
            self.cfg["registration"]["min_points"]))
        for index, cluster in enumerate(clusters):
            if index >= cluster_count or not results[index].candidates:
                unknown.append(cluster)
        if unknown:
            self.viewport.set_point_cloud(metadata["points_world"], unknown)
        if records:
            self.panel.set_feedback(f"Sync complete · {len(records)} candidate pose(s).")
        else:
            self.panel.set_feedback("No matching part was found.", True)
        self._update_workflow_gate()

    def _candidate_selected(self, index: int):
        if index < 0 or index >= len(self.match_candidates):
            return
        record = self.match_candidates[index]
        design = self.scene.designs[record["design_hash"]]
        self.panel.set_pose(record["T_world_part"])
        self.viewport.set_candidate_preview(design, record["T_world_part"])
        notes = []
        if record["low_score"]:
            notes.append("Best score is low; confirm the overlay or use manual placement.")
        if record["has_symmetric_equivalents"]:
            notes.append("This design has symmetric poses. Equivalent poses put drawn seams on different physical seams.")
        if record["result_status"] in {"AMBIGUOUS", "AMBIGUOUS_POSE"}:
            notes.append("This result needs explicit user confirmation.")
        if not notes:
            notes.append("Inspect the ghost mesh over the scan, then press Accept.")
        self.panel.set_candidate_detail(" ".join(notes))

    def _candidate_pose_changed(self, _values):
        row = self.panel.candidate_list.currentRow()
        if row < 0 or row >= len(self.match_candidates):
            return
        record = self.match_candidates[row]
        record["T_world_part"] = self.panel.pose_matrix()
        self.viewport.set_candidate_preview(self.scene.designs[record["design_hash"]],
                                            record["T_world_part"])

    def accept_candidate(self):
        row = self.panel.candidate_list.currentRow()
        if row < 0 or row >= len(self.match_candidates):
            self.panel.set_candidate_detail("No candidate is selected. Manual placement is available.")
            return
        record = self.match_candidates[row]
        design = self.scene.designs[record["design_hash"]]
        T_world_part = self.panel.pose_matrix()
        workpiece_id = self._nearest_unlinked_workpiece(design.mesh_hash, T_world_part)
        snap_enabled = self.panel.scene_setup.snap_ground_truth.isChecked()
        if snap_enabled and workpiece_id is not None:
            T_world_part = np.asarray(self.scene.workpieces[workpiece_id].T_world_part, float).copy()
        instance = self.app_state.add_instance(
            design, T_world_part, source="sync", match_score=record["design_score"],
            workpiece_id=workpiece_id)
        self._rebuild_model()
        if self.panel.current_step == 2:
            if self.app_state.latest_scan_metadata is not None:
                self.viewport.set_point_cloud(self.app_state.latest_scan_metadata["points_world"])
            self.viewport.set_candidate_preview(design, T_world_part)
            self.viewport.set_view_mode("sync")
        self.select_instance(instance.id)
        suffix = " (ground-truth pose snap enabled)" if snap_enabled and workpiece_id else ""
        self.panel.set_candidate_detail(
            f"Accepted {design_name(design)} as sync instance {instance.id[:12]}{suffix}.")
        self.panel.set_feedback("Candidate accepted. Continue to Plan.")
        self._update_workflow_gate()

    def _nearest_unlinked_workpiece(self, design_hash, T_world_part):
        linked_ids = {getattr(instance, "workpiece_id", None)
                      for instance in self.scene.instances.values()}
        candidates = [workpiece for workpiece in self.scene.workpieces.values()
                      if workpiece.design_hash == design_hash and workpiece.id not in linked_ids]
        if not candidates:
            return None
        p_world_instance = np.asarray(T_world_part, float)[:3, 3]
        return min(candidates, key=lambda item: np.linalg.norm(
            np.asarray(item.T_world_part, float)[:3, 3] - p_world_instance)).id

    def manual_place(self):
        design_hash = self.uploaded_design_hash
        row = self.panel.candidate_list.currentRow()
        if design_hash is None and 0 <= row < len(self.match_candidates):
            design_hash = self.match_candidates[row]["design_hash"]
        if design_hash is None or design_hash not in self.scene.designs:
            self.panel.set_candidate_detail("Upload a model or select a candidate before manual placement.")
            return
        design = self.scene.designs[design_hash]
        # The placement button is one click from the ranked candidate panel.
        if row < 0 or row >= len(self.match_candidates):
            self.panel.set_pose(self._manual_default_pose(design))
        instance = self.app_state.add_instance(design, self.panel.pose_matrix(), source="manual")
        self._rebuild_model()
        self.select_instance(instance.id)
        self.panel.set_candidate_detail(f"Manually placed {design_name(design)}. Adjust its pose before planning if needed.")
        self._update_workflow_gate()

    def _refresh_instance_list(self):
        self.panel.set_instances(list(self.scene.instances.values()), self.scene.selected_id,
                                 {key: design_name(design) for key, design in self.scene.designs.items()})
        setup = self.panel.scene_setup
        setup.set_instances(list(self.scene.instances.values()))
        setup.set_designs(self._design_choices(), setup.selected_design_hash())
        setup.set_workpieces(list(self.scene.workpieces.values()),
                             {key: design_name(design) for key, design in self.scene.designs.items()},
                             setup.selected_workpiece_id())

    def _design_choices(self):
        return [(design.mesh_hash, design_name(design))
                for design in self.scene.designs.values()]

    def _setup_design_changed(self, design_hash):
        if design_hash in self.scene.designs:
            self.uploaded_design_hash = design_hash

    def _invalidate_scan_display(self, message):
        self.app_state.set_scan_metadata(None)
        self.latest_matches = []
        self.match_candidates = []
        self.panel.set_candidates([], message)
        self.viewport.clear_candidate_preview()
        self.viewport.set_point_cloud(np.empty((0, 3), float))
        self.viewport.set_layer("cloud", False)

    def _workpiece_bounds(self, workpiece):
        design = self.scene.designs[workpiece.design_hash]
        return world_mesh_bounds(self._design_mesh(design), np.asarray(workpiece.T_world_part, float))

    def _candidate_workpiece_poses(self, mesh, T_world_part, count, existing_bounds):
        cfg_workpiece = self.cfg.get("workpieces", {})
        gap_m = float(cfg_workpiece.get("minimum_gap_m", 0.035))
        base_bounds = world_mesh_bounds(mesh, T_world_part)
        step_x = max(float(base_bounds[1, 0] - base_bounds[0, 0]) + gap_m, gap_m)
        step_y = max(float(base_bounds[1, 1] - base_bounds[0, 1]) + gap_m, gap_m)
        zone = self.cfg["table"]["usable_zone_world_m"]
        span_x = float(zone["x"][1]) - float(zone["x"][0])
        span_y = float(zone["y"][1]) - float(zone["y"][0])
        max_dx = int(np.ceil(span_x / step_x)) + 1
        max_dy = int(np.ceil(span_y / step_y)) + 1
        offsets = [(0, 0)] + sorted(
            [(dx, dy) for dx in range(-max_dx, max_dx + 1)
             for dy in range(-max_dy, max_dy + 1) if (dx, dy) != (0, 0)],
            key=lambda pair: (abs(pair[0]) + abs(pair[1]), abs(pair[0]), pair[0], pair[1]))
        accepted = []
        bounds_so_far = list(existing_bounds)
        for dx, dy in offsets:
            candidate = np.asarray(T_world_part, float).copy()
            candidate[0, 3] += dx * step_x
            candidate[1, 3] += dy * step_y
            try:
                bounds = validate_workpiece_placement(
                    mesh, candidate, zone, float(self.cfg["table"]["height_m"]),
                    bounds_so_far, gap_m)
            except ValueError:
                continue
            accepted.append(candidate)
            bounds_so_far.append(bounds)
            if len(accepted) == int(count):
                return accepted
        raise ValueError(f"Could place {len(accepted)} of {count} workpiece(s) inside the usable zone")

    def add_workpieces_from_setup(self):
        design_hash, x_world, y_world, yaw_deg, count, stable = self.panel.scene_setup.values()
        if design_hash not in self.scene.designs:
            self.panel.scene_setup.status.setText("Upload a design before adding simulated workpieces.")
            return
        design = self.scene.designs[design_hash]
        mesh = self._design_mesh(design)
        T_world_part = workpiece_pose(mesh, x_world, y_world, yaw_deg,
                                      float(self.cfg["table"]["height_m"]), stable)
        existing_bounds = [self._workpiece_bounds(item) for item in self.scene.workpieces.values()]
        try:
            poses = self._candidate_workpiece_poses(mesh, T_world_part, count, existing_bounds)
        except ValueError as error:
            self.panel.set_feedback(str(error), True)
            return
        for T in poses:
            self.app_state.add_workpiece(design, T)
        self._rebuild_model()
        self._invalidate_scan_display("Table changed. Capture a new scan before matching.")
        self.panel.scene_setup.status.setText(
            f"Added {len(poses)} physical {design_name(design)} workpiece(s). Sync to create instances.")

    def add_random_workpiece(self):
        design_hash = self.panel.scene_setup.selected_design_hash()
        if design_hash not in self.scene.designs:
            self.panel.scene_setup.status.setText("Upload or choose a design before random placement.")
            return
        design = self.scene.designs[design_hash]
        mesh = self._design_mesh(design)
        zone = self.cfg["table"]["usable_zone_world_m"]
        rng = np.random.default_rng()
        existing_bounds = [self._workpiece_bounds(item) for item in self.scene.workpieces.values()]
        attempts = int(self.cfg.get("workpieces", {}).get("random_placement_attempts", 300))
        stable = self.panel.scene_setup.stable_rest.isChecked()
        for _ in range(attempts):
            T = workpiece_pose(mesh,
                rng.uniform(float(zone["x"][0]), float(zone["x"][1])),
                rng.uniform(float(zone["y"][0]), float(zone["y"][1])),
                rng.uniform(-180.0, 180.0), float(self.cfg["table"]["height_m"]), stable)
            try:
                validate_workpiece_placement(mesh, T, zone,
                    float(self.cfg["table"]["height_m"]), existing_bounds,
                    float(self.cfg.get("workpieces", {}).get("minimum_gap_m", 0.035)))
            except ValueError:
                continue
            self.app_state.add_workpiece(design, T)
            self._rebuild_model()
            self._invalidate_scan_display("Table changed. Capture a new scan before matching.")
            self.panel.scene_setup.status.setText("Added one randomized physical workpiece.")
            return
        self.panel.scene_setup.status.setText(
            f"No clear randomized placement found after {attempts} attempts.")

    def delete_selected_workpiece(self):
        workpiece_id = self.panel.scene_setup.selected_workpiece_id()
        if workpiece_id not in self.scene.workpieces:
            return
        self.app_state.remove_workpiece(workpiece_id)
        self._rebuild_model()
        self._invalidate_scan_display("Table changed. Capture a new scan before matching.")
        self.panel.scene_setup.status.setText("Deleted the selected physical workpiece and its linked instance.")

    def reset_table(self):
        self.app_state.reset_table()
        self._rebuild_model()
        self._invalidate_scan_display("Table reset. Add physical workpieces, then scan and match.")
        self.panel.scene_setup.status.setText("Table reset; uploaded designs remain in the catalog.")

    def _design_mesh(self, design: PartDesign):
        if design.mesh_hash not in self._surface_mesh_cache:
            self._surface_mesh_cache[design.mesh_hash] = trimesh.load(
                _design_path(design), force="mesh", process=False)
        return self._surface_mesh_cache[design.mesh_hash]

    def _update_seam_surface_metrics(self, instance_id, sequence=None):
        if instance_id is None or instance_id not in self.scene.instances:
            self.panel.set_seam_metrics()
            return
        instance = self.scene.instances[instance_id]
        design = self.scene.designs[instance.design_hash]
        paths = [path if isinstance(path, SeamPath) else SeamPath.from_dict(path)
                 for path in design.weld_paths]
        paths = [path for path in paths if path.enabled]
        if not paths:
            self.panel.set_seam_metrics()
            return
        T_world_part = np.asarray(instance.T_world_part, float)
        distances = [seam_surface_distances(self._design_mesh(design), path, T_world_part)
                     for path in paths]
        max_surface_mm = max((float(np.max(values)) * 1000 for values in distances), default=0.0)
        max_wire_tip_mm = None
        max_contact_tip_mm = None
        if sequence is not None and sequence.success:
            wire_tip_distances = []
            contact_tip_distances = []
            for path, plan in zip(paths, sequence.seam_plans):
                seam_points_world = path.points_in_world(T_world_part)
                for waypoint, p_world_seam in zip(plan.waypoints, seam_points_world):
                    p_world_wire, R_world_tcp = tcp_pose(self.model, waypoint.q)
                    p_world_contact, _ = site_pose(self.model, waypoint.q, "contact_tip")
                    wire_tip_distances.append(float(np.linalg.norm(p_world_wire-p_world_seam)))
                    contact_tip_distances.append(float(np.dot(
                        p_world_seam-p_world_contact,R_world_tcp[:,2])))
            if wire_tip_distances and contact_tip_distances:
                max_wire_tip_mm = max(wire_tip_distances) * 1000
                max_contact_tip_mm = max(contact_tip_distances) * 1000
        self.panel.set_seam_metrics(
            max_surface_mm,max_wire_tip_mm,max_contact_tip_mm,
            float(self.cfg["weld"]["arc_length_m"]) * 1000,
            float(self.cfg["weld"]["ctwd_m"]) * 1000)

    def _drawing_context(self):
        instance_id = self.scene.selected_id
        if instance_id is None or instance_id not in self.scene.instances:
            raise ValueError("Select an instance before editing its seams.")
        instance = self.scene.instances[instance_id]
        design = self.scene.designs[instance.design_hash]
        document = self._path_documents.get(design.mesh_hash)
        if document is None:
            paths = [path if isinstance(path, SeamPath) else SeamPath.from_dict(path)
                     for path in design.weld_paths]
            document = PathDocument(paths)
            self._path_documents[design.mesh_hash] = document
        return instance, design, document, self._design_mesh(design)

    def _refresh_drawing_panel(self, instance_id=None):
        if instance_id is None:
            instance_id = self.scene.selected_id
        if instance_id is None or instance_id not in self.scene.instances:
            self.panel.drawing.set_paths([], None)
            self.panel.drawing.set_status("Select an instance, then draw on its CAD surface.")
            return
        instance, _design, document, _mesh = self._drawing_context()
        if self._selected_path_id not in {path.id for path in document.paths}:
            self._selected_path_id = None
        self.panel.drawing.set_paths(document.paths, self._selected_path_id)
        self.viewport.set_path_actors(self.scene, instance_id, self._selected_path_id)

    def _drawing_settings_changed(self, settings):
        self._drawing_settings = dict(settings)
        self._update_sketch_grid()

    def _start_drawing(self, tool):
        try:
            self._drawing_context()
        except (ValueError, KeyError) as error:
            self.panel.drawing.set_status(str(error))
            return
        self._drawing_tool = str(tool)
        self._drawing_points.clear()
        self._drawing_normals.clear()
        self.panel.drawing.set_active(True)
        self.panel.drawing.set_status(f"{tool.replace('_', ' ').title()}: click the selected CAD surface.")
        self.viewport.begin_surface_pick("draw")

    def _cancel_drawing(self, preserve_status=False):
        self.viewport.cancel_surface_pick()
        self._drawing_tool = None
        self._drawing_points.clear()
        self._drawing_normals.clear()
        self.panel.drawing.set_active(False)
        if not preserve_status:
            self.panel.drawing.set_status("Drawing cancelled.")

    def _begin_plane_pick(self):
        try:
            self._drawing_context()
        except (ValueError, KeyError) as error:
            self.panel.drawing.set_status(str(error))
            return
        self.viewport.begin_surface_pick("plane")
        self.panel.drawing.set_status("Click a face on the selected instance to define the sketch plane.")

    def _handle_surface_pick(self, mode, payload):
        instance_id = self.scene.selected_id
        if instance_id is None or payload.get("instance_id") != instance_id:
            self.panel.drawing.set_status("Draw on the selected instance. Select it first if needed.")
            return
        try:
            instance, design, document, mesh = self._drawing_context()
            T_world_part = np.asarray(instance.T_world_part, float)
            T_part_world = np.linalg.inv(T_world_part)
            point_world = np.asarray(payload["point_world"], float)
            point_part = T_part_world[:3, :3]@point_world + T_part_world[:3, 3]
            face_id = int(payload.get("face_id", -1))
            if 0 <= face_id < len(mesh.faces):
                normal_part = np.asarray(mesh.face_normals[face_id], float).copy()
            else:
                face_id = int(np.argmin(np.linalg.norm(np.asarray(mesh.triangles_center)-point_part, axis=1)))
                normal_part = np.asarray(mesh.face_normals[face_id], float).copy()
            normal_part /= max(float(np.linalg.norm(normal_part)), 1e-12)
            if mode == "plane":
                origin = point_part.copy()
                basis = np.eye(3)[int(np.argmin(np.abs(normal_part)))]
                u = basis-np.dot(basis, normal_part)*normal_part
                u /= np.linalg.norm(u)
                v = np.cross(normal_part, u)
                self._sketch_planes[design.mesh_hash] = (origin, u, v)
                self.panel.drawing.set_status(
                    f"Sketch plane set at CAD coordinates ({origin[0]*1000:.1f}, "
                    f"{origin[1]*1000:.1f}, {origin[2]*1000:.1f}) mm.")
                self._update_sketch_grid()
                return
            if mode != "draw" or self._drawing_tool is None:
                return
            plane = self._sketch_planes.get(design.mesh_hash)
            if plane is None:
                basis = np.eye(3)[int(np.argmin(np.abs(normal_part)))]
                u = basis-np.dot(basis, normal_part)*normal_part
                u /= np.linalg.norm(u)
                plane = (point_part.copy(), u, np.cross(normal_part, u))
                self._sketch_planes[design.mesh_hash] = plane
                self._update_sketch_grid()
            point_part = self._constrain_draw_point(mesh, point_part, document.paths, plane)
            self._drawing_points.append(point_part)
            self._drawing_normals.append(normal_part)
            tool = self._drawing_tool
            needed = {"line": 2, "arc": 3, "circle": 2, "rectangle": 2,
                      "edge_trace": 2}.get(tool)
            self.panel.drawing.set_status(
                f"{tool.replace('_', ' ').title()}: {len(self._drawing_points)} pick(s)" +
                (f" · {needed-len(self._drawing_points)} remaining" if needed else " · Finish when ready"))
            if needed is not None and len(self._drawing_points) >= needed:
                self._finish_drawing()
            else:
                self.viewport.begin_surface_pick("draw")
        except Exception as error:
            self._cancel_drawing(preserve_status=True)
            self.panel.drawing.set_status(f"Could not use that pick: {error}")

    def _constrain_draw_point(self, mesh, point_part, paths, plane):
        point = np.asarray(point_part, float).copy()
        origin, u, v = plane
        settings = self._drawing_settings
        if self._drawing_points:
            anchor = np.asarray(self._drawing_points[0], float)
            delta = point-anchor
            du, dv = float(np.dot(delta, u)), float(np.dot(delta, v))
            if settings.get("ortho"):
                if abs(du) >= abs(dv): dv = 0.0
                else: du = 0.0
            if settings.get("polar"):
                radius = float(np.hypot(du, dv))
                increment = np.deg2rad(float(self.cfg["drawing"].get("polar_increment_deg", 15.0)))
                angle = np.arctan2(dv, du)
                angle = round(angle/increment)*increment
                du, dv = radius*np.cos(angle), radius*np.sin(angle)
            point = anchor+du*u+dv*v+np.dot(delta, np.cross(u, v))*np.cross(u, v)
        if self.panel.drawing.show_grid.isChecked():
            spacing = max(float(settings.get("grid_spacing_m", .01)), 1e-4)
            relative = point-np.asarray(origin, float)
            uu, vv = np.dot(relative, u), np.dot(relative, v)
            point = np.asarray(origin)+round(uu/spacing)*spacing*u+round(vv/spacing)*spacing*v
        snap = str(settings.get("snap", "nearest"))
        if snap != "none":
            candidate, _label, distance = snap_point(
                mesh, point, snap, paths,
                float(settings.get("snap_tolerance_m", .008)),
                self._drawing_points[0] if self._drawing_points else None)
            if np.isfinite(distance) and distance <= float(settings.get("snap_tolerance_m", .008)):
                point = np.asarray(candidate, float)
        surface, distance, _face = trimesh.proximity.closest_point_naive(mesh, point[None, :])
        if float(distance[0]) <= max(float(settings.get("snap_tolerance_m", .008)), .002):
            point = surface[0]
        return point

    def _add_numeric_draw_point(self, point_part):
        if self._drawing_tool is None:
            self.panel.drawing.set_status("Start a drawing tool before entering numeric points.")
            return
        try:
            _instance, _design, document, mesh = self._drawing_context()
            point = np.asarray(point_part, float)
            point, _distance, face = trimesh.proximity.closest_point_naive(mesh, point[None, :])
            if float(_distance[0]) > float(self._drawing_settings.get("snap_tolerance_m", .008)):
                raise ValueError(f"numeric point is {_distance[0]*1000:.1f} mm from the CAD surface")
            self._drawing_points.append(point[0])
            self._drawing_normals.append(np.asarray(mesh.face_normals[int(face[0])], float))
            self.panel.drawing.set_status(f"Added numeric surface point {len(self._drawing_points)}.")
        except Exception as error:
            self.panel.drawing.set_status(str(error))

    def _finish_drawing(self):
        if self._drawing_tool is None:
            return
        tool = self._drawing_tool
        points = [np.asarray(point, float) for point in self._drawing_points]
        normals = [np.asarray(normal, float) for normal in self._drawing_normals]
        settings = self._drawing_settings
        try:
            instance, design, document, mesh = self._drawing_context()
            options = {"layer": str(settings.get("layer") or "weld"),
                       "name": f"{tool.replace('_', ' ').title()} seam"}
            spacing = float(settings.get("spacing_m", .01))
            tolerance = float(settings.get("snap_tolerance_m", .008))
            if tool == "line":
                base = seam_from_surface_points(mesh, points[0], points[1], spacing,
                    tolerance, normal_start_part=normals[0], normal_end_part=normals[1],
                    corner_bisector_threshold_deg=float(self.cfg["ui"].get(
                        "corner_bisector_threshold_deg", 25.0)))
                path = SeamPath(base.id, base.waypoints, options["name"], layer=options["layer"])
            elif tool == "polyline":
                path = polyline_path(mesh, points, spacing, tolerance, **options)
            elif tool == "arc":
                path = arc_path(mesh, points, spacing, tolerance, **options)
            elif tool == "circle":
                path = circle_path(mesh, points[0], points[1], normals[0], spacing, tolerance, **options)
            elif tool == "rectangle":
                origin, u, v = self._sketch_planes[design.mesh_hash]
                path = rectangle_path(mesh, points[0], points[1], origin, u, v,
                                      spacing, tolerance, **options)
            elif tool == "spline":
                path = spline_path(mesh, points, spacing, tolerance,
                                   samples_per_segment=int(self.cfg["drawing"].get(
                                       "spline_samples_per_segment", 8)), **options)
            elif tool == "edge_trace":
                path = edge_trace_path(mesh, points[0], points[1], spacing, tolerance,
                    feature_angle_deg=float(self.cfg["drawing"].get(
                        "edge_trace_feature_angle_deg", 25.0)), **options)
            else:
                raise ValueError(f"unsupported drawing tool {tool}")
            document.add(path)
            self._selected_path_id = path.id
            self.app_state.update_design_paths(design.mesh_hash, document.paths)
            self.panel.drawing.set_status(
                f"Added {path.name} on layer '{path.layer}' with {len(path.waypoints)} surface points.")
            self._refresh_drawing_panel(instance.id)
            self._update_seam_surface_metrics(instance.id)
        except Exception as error:
            self.panel.drawing.set_status(f"Drawing failed: {error}")
        finally:
            self._cancel_drawing(preserve_status=True)

    def _update_sketch_grid(self, *_):
        instance_id = self.scene.selected_id
        if instance_id is None or instance_id not in self.scene.instances:
            self.viewport.set_sketch_grid(np.eye(4), np.zeros(3), np.array([1,0,0]),
                np.array([0,1,0]), .01, .25, False)
            return
        instance = self.scene.instances[instance_id]
        design_hash = instance.design_hash
        plane = self._sketch_planes.get(design_hash)
        if plane is None:
            self.viewport.set_sketch_grid(np.eye(4), np.zeros(3), np.array([1,0,0]),
                np.array([0,1,0]), .01, .25, False)
            return
        self.viewport.set_sketch_grid(np.asarray(instance.T_world_part, float), *plane,
            float(self._drawing_settings.get("grid_spacing_m", .01)),
            float(self.cfg["drawing"].get("sketch_grid_half_extent_m", .25)),
            self.panel.drawing.show_grid.isChecked())

    def _select_path(self, path_id):
        self._selected_path_id = str(path_id) if path_id else None
        self._refresh_drawing_panel()

    def _commit_path_document(self, design, document):
        self.app_state.update_design_paths(design.mesh_hash, document.paths)
        self.panel.set_plan_controls(False, False)
        self._refresh_drawing_panel()
        self._update_seam_surface_metrics(self.scene.selected_id)

    def _delete_path(self, path_id):
        try:
            _instance, design, document, _mesh = self._drawing_context()
            document.delete(path_id)
            self._selected_path_id = None
            self._commit_path_document(design, document)
            self.panel.drawing.set_status("Deleted seam path.")
        except Exception as error:
            self.panel.drawing.set_status(str(error))

    def _undo_path_edit(self):
        try:
            _instance, design, document, _mesh = self._drawing_context()
            if document.undo():
                self._commit_path_document(design, document)
                self.panel.drawing.set_status("Undo complete.")
        except Exception as error:
            self.panel.drawing.set_status(str(error))

    def _redo_path_edit(self):
        try:
            _instance, design, document, _mesh = self._drawing_context()
            if document.redo():
                self._commit_path_document(design, document)
                self.panel.drawing.set_status("Redo complete.")
        except Exception as error:
            self.panel.drawing.set_status(str(error))

    def _apply_path_edit(self, operation, values):
        try:
            _instance, design, document, mesh = self._drawing_context()
            selected = next((path for path in document.paths if path.id == self._selected_path_id), None)
            if selected is None:
                raise ValueError("Select a seam in the path list first.")
            a, b, c = float(values["a"]), float(values["b"]), float(values["c"])
            if operation == "move":
                updated = translate_path(selected, np.asarray([a,b,c])/1000.0)
            elif operation == "rotate":
                center = np.mean(np.asarray([w.p_part for w in selected.waypoints]), axis=0)
                updated = rotate_path(selected, (a,b,c), center)
            elif operation == "copy":
                center = np.mean(np.asarray([w.p_part for w in selected.waypoints]), axis=0)
                translation = np.asarray([a,b,c])/1000.0
                duplicate = copy_path(selected, translation, (0,0,0),
                                      new_id=uuid4().hex[:12], center_part=center)
                duplicate = SeamPath(duplicate.id, duplicate.waypoints,
                    f"{selected.name} copy", duplicate.joint_type, duplicate.parameters,
                    duplicate.travel_direction, duplicate.enabled, duplicate.layer)
                document.add(duplicate)
                self._selected_path_id = duplicate.id
                self._commit_path_document(design, document)
                return
            elif operation == "mirror":
                updated = mirror_path(selected, str(values.get("mirror_plane", "yz")), a/1000.0)
            elif operation == "offset":
                updated = offset_path(mesh, selected, a/1000.0,
                                      float(self._drawing_settings.get("snap_tolerance_m", .008)))
            elif operation == "trim":
                updated = trim_path(selected, a/1000.0, b/1000.0)
            elif operation == "extend":
                updated = extend_path(selected, max(0,a)/1000.0, max(0,b)/1000.0)
            elif operation == "fillet":
                updated = fillet_path(selected, abs(a)/1000.0,
                    int(self.cfg["drawing"].get("fillet_samples_per_corner", 7)))
            elif operation == "set_layer":
                updated = SeamPath(selected.id, selected.waypoints, selected.name,
                    selected.joint_type, selected.parameters, selected.travel_direction,
                    selected.enabled, str(self._drawing_settings.get("layer") or "weld"))
            else:
                raise ValueError(f"unknown edit operation {operation}")
            document.replace([updated if path.id == selected.id else path for path in document.paths])
            self._commit_path_document(design, document)
            self.panel.drawing.set_status(f"Applied {operation} to {updated.name}.")
        except Exception as error:
            self.panel.drawing.set_status(f"Edit failed: {error}")

    def select_instance(self, instance_id):
        if instance_id is not None and instance_id not in self.scene.instances:
            return
        if self._drawing_tool is not None and instance_id != self.scene.selected_id:
            self._cancel_drawing()
        self.app_state.select(instance_id)
        self.viewport.update_selection(self.scene.hovered_id, instance_id)
        self._refresh_drawing_panel(instance_id)
        self._refresh_instance_list()
        self._update_seam_surface_metrics(instance_id)
        if instance_id is None:
            self.panel.set_selection_status("Nothing selected")
            self._status_context = "No instance selected"
        else:
            instance = self.scene.instances[instance_id]
            design = self.scene.designs[instance.design_hash]
            obstacles = len(self.scene.obstacle_instances(instance_id))
            physical = (f"workpiece {instance.workpiece_id[:8]}"
                        if instance.workpiece_id else "draw-only instance")
            self.panel.set_selection_status(
                f"Instance {instance_id} · {design_name(design)} · {physical} · "
                f"{obstacles} other instance(s) are planner obstacles")
            self._status_context = f"Selected instance {instance_id[:12]} · {design_name(design)} · {physical}"
        ready = self._validate_current_plan()[0] if self.app_state.current_plan else False
        self.panel.set_plan_controls(self._active_worker is not None, ready)
        self.statusBar().showMessage(self._status_context)

    def _hover_instance(self, instance_id, latency_ms: float):
        self.app_state.hover(instance_id)
        self.viewport.update_selection(instance_id, self.scene.selected_id)
        if instance_id is None:
            self.panel.set_selection_status("Hover · empty space")
            self._status_context = f"Hover · empty space · {self.measured_fps:.1f} FPS"
        elif instance_id in self.scene.instances:
            instance = self.scene.instances[instance_id]
            design = self.scene.designs[instance.design_hash]
            physical = f"workpiece {instance.workpiece_id[:8]}" if instance.workpiece_id else "draw-only"
            self.panel.set_selection_status(
                f"Hover · {instance_id} · {design_name(design)} · {physical} · {latency_ms:.2f} ms pick")
            self._status_context = f"Hover instance {instance_id[:12]} · {design_name(design)} · {physical}"
        self.statusBar().showMessage(f"{self._status_context} · {latency_ms:.2f} ms pick")

    def _hover_workpiece(self, workpiece_id, latency_ms: float):
        if workpiece_id is None or workpiece_id not in self.scene.workpieces:
            return
        workpiece = self.scene.workpieces[workpiece_id]
        design = self.scene.designs[workpiece.design_hash]
        linked = next((item for item in self.scene.instances.values()
                       if item.workpiece_id == workpiece_id), None)
        status = (f"Physical workpiece {workpiece_id} · {design_name(design)} · "
                  + (f"instance {linked.id[:12]}" if linked else "no instance · not weldable"))
        self.panel.set_selection_status(f"Hover · {status} · {latency_ms:.2f} ms pick")
        self._status_context = f"Hover {status}"
        self.statusBar().showMessage(f"{self._status_context} · {latency_ms:.2f} ms pick")

    def _click_workpiece(self, workpiece_id):
        self.select_instance(None)
        if workpiece_id not in self.scene.workpieces:
            return
        workpiece = self.scene.workpieces[workpiece_id]
        design = self.scene.designs[workpiece.design_hash]
        linked = next((item for item in self.scene.instances.values()
                       if item.workpiece_id == workpiece_id), None)
        self._status_context = (f"Physical workpiece {workpiece_id} · {design_name(design)} · "
                                + (f"instance {linked.id[:12]}" if linked else "no instance · not weldable"))
        self.panel.set_selection_status(self._status_context)
        self.statusBar().showMessage(self._status_context)

    def _rebuild_model(self):
        self._playback_timer.stop()
        self._playback_samples = []
        self._playback_duration_s = 0.0
        self.panel.set_duration(0.0)
        self.panel.set_plan_controls(False, False)
        qpos = np.asarray(self.data.qpos[:6], float).copy()
        self.model = self.app_state.rebuild_model(
            lambda scene: build_scene(scene, self.config_path))
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:6] = qpos
        mujoco.mj_forward(self.model, self.data)
        self.viewport.rebuild(self.model, self.scene)
        self.viewport.update_robot_pose(self.data.qpos[:6])
        if self.app_state.latest_scan_metadata is not None:
            self.viewport.set_point_cloud(self.app_state.latest_scan_metadata["points_world"])
        self.viewport.set_view_mode("sync" if self.panel.current_step == 2 else "workcell")
        self._refresh_drawing_panel(self.scene.selected_id)
        self._update_sketch_grid()
        self._refresh_instance_list()
        self._update_seam_surface_metrics(self.scene.selected_id)

    def plan_selected(self):
        instance_id = self.scene.selected_id
        if instance_id is None:
            self.panel.set_validation("Select a part instance before planning.")
            return
        instance = self.scene.instances[instance_id]
        design = self.scene.designs[instance.design_hash]
        paths = [path if isinstance(path, SeamPath) else SeamPath.from_dict(path)
                 for path in design.weld_paths]
        paths = [path for path in paths if path.enabled]
        if not paths:
            self.panel.set_validation("This design has no enabled seam. Draw a seam in CAD Sketch first.")
            return
        seams_with_poses = [(path, np.asarray(instance.T_world_part, float)) for path in paths]
        self._planning_snapshot = {
            "instance_id": instance_id,
            "design_hash": instance.design_hash,
            "pose": np.asarray(instance.T_world_part, float).copy(),
            "path_json": [path.to_dict() for path in paths],
            "orientation_offset_rpy_deg": self.panel.orientation_offset_rpy_deg(),
        }
        planner_cfg = dict(self.cfg["planner"])
        if self.panel.reorient_mode.currentIndex() == 1:
            preview_signature = (instance.id, repr(instance.T_world_part),
                                 repr(paths[0].to_dict()), self.panel.orientation_offset_rpy_deg())
            if getattr(self, "_successful_preview_signature", None) != preview_signature:
                self.panel.set_validation("Finish a successful reorientation preview before planning.")
                return
            _, R_world_tcp = tcp_pose(self.model, self._preview_q)
            planner_cfg["locked_rotation_world_tcp"] = R_world_tcp.tolist()
            planner_cfg["initial_q"] = list(self._preview_q)
            roll_deg = float(np.rad2deg(self._preview_roll))
            planner_cfg["roll_samples_deg"] = [roll_deg]
            planner_cfg["roll_coarse_samples_deg"] = [roll_deg]
            planner_cfg["roll_refine_offsets_deg"] = []
        self._preview_timer.stop()
        self.viewport.set_ghost_pose(None, False)
        worker = _PlanWorker(self.model, seams_with_poses, self.cfg["weld"],
                             planner_cfg,
                             self._planning_snapshot["orientation_offset_rpy_deg"])
        worker.signals.progress.connect(self._plan_progress)
        worker.signals.finished.connect(self._plan_finished)
        worker.signals.failed.connect(self._plan_failed)
        self._active_worker = worker
        self.panel.set_plan_controls(True, False)
        self.panel.set_validation("Planning seams and checked free-space transitions…")
        QThreadPool.globalInstance().start(worker)

    def cancel_plan(self):
        if self._active_worker is not None:
            self._active_worker.cancel()
            self.panel.set_validation("Cancellation requested…")

    def _orientation_settings_changed(self):
        self._successful_preview_signature = None
        self._preview_timer.stop()
        if self.panel.reorient_mode.currentIndex() == 0:
            self.viewport.hide_rotation_gizmo()
        if self._active_worker is not None or self.panel.current_step != 3:
            return
        instance = self.scene.instances.get(self.scene.selected_id)
        if instance is None:
            self.panel.set_validation("Select a matched part to preview reorientation.")
            return
        design = self.scene.designs[instance.design_hash]
        paths = (p if isinstance(p, SeamPath) else SeamPath.from_dict(p)
                 for p in design.weld_paths)
        seam = next((p for p in paths if p.enabled), None)
        if seam is None:
            self.panel.set_validation("Draw an enabled seam to preview reorientation.")
            return
        key = (instance.id, repr(instance.T_world_part), repr(seam.to_dict()))
        if key != self._preview_key:
            self._preview_roll = self._preview_q = None
        self._preview_key = key
        current = self.app_state.current_plan
        if current and current["instance_id"] == instance.id and current["sequence"].success:
            first = current["sequence"].seam_plans[0].waypoints[0]
            self._preview_roll, self._preview_q = first.roll_rad, first.q
        self._playback_timer.stop()
        self._playback_started_at = None
        self.app_state.invalidate_plan_on_change()
        self._playback_samples = []
        self._playback_duration_s = 0.0
        self.panel.set_duration(0.0)
        self.panel.set_plan_controls(False, False)
        self.viewport.set_plan([])
        self.viewport.set_ghost_pose(None, False)
        self._update_seam_surface_metrics(instance.id)
        self.panel.set_validation("Checking seam start…")
        perpendicular_start = self.panel.reorient_mode.currentIndex() == 1
        self._preview_steps = preview_seam_start(
            self.model, seam, np.asarray(instance.T_world_part, float),
            self.cfg["weld"], self.cfg["planner"], self.panel.orientation_offset_rpy_deg(),
            self.data.qpos.copy() if self._preview_q is None else self._preview_q,
            self._preview_roll, perpendicular_start=perpendicular_start,
            table_normal_world=self.cfg["table"].get("normal_world", [0.0, 0.0, 1.0]))
        self._preview_timer.start(0)

    def _gizmo_rotation_changed(self, offset_world):
        if self.panel.reorient_mode.currentIndex() != 1:
            return
        angles = Rotation.from_matrix(np.asarray(offset_world, float)).as_euler("xyz", degrees=True)
        blockers = [QSignalBlocker(control) for control in self.panel.reorient_controls.values()]
        for axis, value in zip(("rx", "ry", "rz"), angles):
            self.panel.reorient_controls[axis].setValue(float(value))
        del blockers
        self._orientation_settings_changed()

    def _advance_orientation_preview(self):
        if self.scene.selected_id != self._preview_key[0] or self._active_worker is not None:
            return
        try:
            next(self._preview_steps)
        except StopIteration as done:
            q, roll, message = done.value
            if q is None:
                self.panel.set_validation(message + ". Holding previous pose. Adjust orientation before planning.")
                return
            self._successful_preview_signature = (*self._preview_key, self.panel.orientation_offset_rpy_deg())
            self._preview_q, self._preview_roll = q, roll
            self.data.qpos[:] = q
            mujoco.mj_forward(self.model, self.data)
            self.viewport.update_robot_pose(q)
            if self.panel.reorient_mode.currentIndex() == 1:
                p_tcp, R_world_tcp = tcp_pose(self.model, q)
                offset_world = Rotation.from_euler(
                    "xyz", self.panel.orientation_offset_rpy_deg(), degrees=True).as_matrix()
                self.viewport.set_rotation_gizmo(p_tcp, R_world_tcp, offset_world)
            else:
                self.viewport.hide_rotation_gizmo()
            self.viewport.plotter.render()
            self.panel.set_validation(
                "TCP-to-nozzle line is vertical to the table. Drag the TCP gizmo to adjust, then Plan."
                if self.panel.reorient_mode.currentIndex() == 1 else
                "Seam start preview. Click Plan to validate the full motion.")
        except (ValueError, IndexError, KeyError) as error:
            self.panel.set_validation(f"Cannot preview seam start — {error}")
        else:
            self._preview_timer.start(0)

    def _set_tcp_position_live(self, position_local_m):
        self._successful_preview_signature = None
        self._preview_timer.stop()
        self._preview_key = None
        position_local_m = np.asarray(position_local_m, float).reshape(3)
        if self._active_worker is not None:
            self.panel.scan_panel.set_tcp_position(self._tcp_position_local_m)
            self.panel.scan_panel.tcp_status.setText("TCP cannot change while planning is running.")
            return
        self._tcp_position_local_m = position_local_m.copy()
        self.cfg["torch"]["wire_tip_local_m"] = position_local_m.tolist()
        self.cfg["torch"]["tcp_local_m"] = position_local_m.tolist()
        # Keep the contact tip at the configured wire stickout behind the live
        # TCP along the torch's calibrated local axis. The planner measures
        # CTWD from this site, so moving only the TCP would leave stale geometry.
        tcp_axis_local = np.asarray(self.cfg["torch"]["tcp_axis_body_local"], float)
        tcp_axis_local /= np.linalg.norm(tcp_axis_local)
        contact_tip_local_m = position_local_m - float(self.cfg["weld"]["wire_stickout_m"]) * tcp_axis_local
        nozzle_end_local_m = position_local_m - float(
            self.cfg["torch"]["nozzle_to_wire_m"]) * tcp_axis_local
        self.cfg["torch"]["contact_tip_local_m"] = contact_tip_local_m.tolist()
        self.cfg["torch"]["nozzle_end_local_m"] = nozzle_end_local_m.tolist()
        for site_name in ("tcp", "wire_tip"):
            site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
            if site_id >= 0:
                self.model.site_pos[site_id] = position_local_m
        contact_tip_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "contact_tip")
        if contact_tip_id >= 0:
            self.model.site_pos[contact_tip_id] = contact_tip_local_m
        nozzle_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "nozzle_end")
        if nozzle_site_id >= 0:
            self.model.site_pos[nozzle_site_id] = nozzle_end_local_m
        nozzle_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM,
                                           "torch_nozzle_collision")
        if nozzle_geom_id >= 0:
            self.model.geom_pos[nozzle_geom_id] = (
                nozzle_end_local_m - .5 * float(self.cfg["torch"]["nozzle_collision_length_m"])
                * tcp_axis_local)
        marker_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "wire_tip_marker")
        if marker_id >= 0:
            self.model.geom_pos[marker_id] = position_local_m
        mujoco.mj_forward(self.model, self.data)
        self.viewport.update_robot_pose(self.data.qpos[:6])
        self.viewport.plotter.render()
        self.app_state.invalidate_plan_on_change()
        self._playback_timer.stop()
        self._playback_started_at = None
        self._playback_samples = []
        self._playback_duration_s = 0.0
        self.panel.set_duration(0.0)
        self.panel.set_plan_controls(False, False)
        self.viewport.set_plan([])
        self.panel.scan_panel.set_tcp_position(position_local_m)
        self.panel.scan_panel.tcp_status.setText(
            "TCP and contact tip updated live · re-plan before playback or welding.")

    def _save_tcp_position_default(self, position_local_m):
        position_local_m = tuple(float(value) for value in position_local_m)
        try:
            config_text = self.config_path.read_text(encoding="utf-8")
            tcp_axis_local = np.asarray(self.cfg["torch"]["tcp_axis_body_local"], float)
            tcp_axis_local /= np.linalg.norm(tcp_axis_local)
            contact_tip_local_m = np.asarray(position_local_m) - float(
                self.cfg["weld"]["wire_stickout_m"]) * tcp_axis_local
            nozzle_end_local_m = np.asarray(position_local_m) - float(
                self.cfg["torch"]["nozzle_to_wire_m"]) * tcp_axis_local
            values = {
                "wire_tip_local_m": position_local_m,
                "tcp_local_m": position_local_m,
                "contact_tip_local_m": contact_tip_local_m,
                "nozzle_end_local_m": nozzle_end_local_m,
            }
            for key, point in values.items():
                value_text = "[" + ", ".join(f"{value:.9f}" for value in point) + "]"
                pattern = rf"(?m)^(\s*{key}:\s*)\[[^\]]*\]"
                config_text, count = re.subn(pattern, lambda match: match.group(1) + value_text,
                                              config_text, count=1)
                if count != 1:
                    raise ValueError(f"Could not locate torch.{key} in the config")
            self.config_path.write_text(config_text, encoding="utf-8")
            self.panel.scan_panel.set_tcp_saved(position_local_m)
        except Exception as error:
            self.panel.scan_panel.tcp_status.setText(f"Could not save TCP default: {error}")

    def _plan_progress(self, progress):
        self.panel.set_progress(progress.get("phase", "planning"),
                                progress.get("completed", 0), progress.get("total", 0))

    def _plan_finished(self, sequence):
        self._active_worker = None
        plans = list(sequence.seam_plans)
        snapshot = self._planning_snapshot
        instance_id = snapshot["instance_id"]
        current_instance = self.scene.instances.get(instance_id)
        if (current_instance is None or
                current_instance.design_hash != snapshot["design_hash"] or
                not np.allclose(np.asarray(current_instance.T_world_part, float), snapshot["pose"]) or
                [path.to_dict() if isinstance(path, SeamPath) else SeamPath.from_dict(path).to_dict()
                 for path in self.scene.designs[snapshot["design_hash"]].weld_paths
                 if (path.enabled if isinstance(path, SeamPath) else path.get("enabled", True))]
                != snapshot["path_json"] or
                tuple(self.panel.orientation_offset_rpy_deg()) !=
                tuple(snapshot["orientation_offset_rpy_deg"])):
            self.app_state.invalidate_plan_on_change()
            self.panel.set_validation("The scene or seam changed during planning. Plan again.")
            self.panel.set_plan_controls(False, False)
            return
        current = {"sequence": sequence,
                   "instance_id": instance_id,
                   "instance_pose": snapshot["pose"],
                   "design_hash": snapshot["design_hash"]}
        self.app_state.set_current_plan(current)
        self.viewport.set_plan(plans, sequence.transition_paths)
        self._show_validation(sequence)
        failed_plan = next((plan for plan in sequence.seam_plans
                            if not plan.success and plan.diagnostic_q is not None), None)
        if failed_plan is not None:
            self.viewport.set_ghost_pose(failed_plan.diagnostic_q, True,
                                         color=(0.9, 0.12, 0.08))
            self.panel.set_validation(
                self.panel.validation_label.text() + "\nRejected pose is shown in red.")
        self._update_seam_surface_metrics(instance_id, sequence)
        if sequence.success:
            self._playback_samples = self._build_playback_samples(sequence)
            self._playback_duration_s = self._playback_samples[-1]["time_s"] if self._playback_samples else 0.0
            self.panel.set_duration(self._playback_duration_s)
        else:
            self._playback_samples = []
            self._playback_duration_s = 0.0
            self.panel.set_duration(0.0)
        self.panel.set_plan_controls(False, self._validate_current_plan()[0])

    def _plan_failed(self, message):
        self._active_worker = None
        self.app_state.current_plan = None
        self.app_state.plan_stale = True
        self.panel.set_validation(f"Planner error: {message}")
        self.panel.set_plan_controls(False, False)

    def _show_validation(self, sequence):
        rows = []
        for plan_index, plan in enumerate(sequence.seam_plans):
            rows.append(f"Seam {plan_index + 1}: {'PASS' if plan.success else 'FAIL'}"
                        + (f" — {plan.reason}" if plan.reason else ""))
            for waypoint in plan.waypoints:
                failed = bool(waypoint.collisions)
                reasons = []
                if waypoint.ctwd_error_m > float(self.cfg["planner"]["position_tolerance_m"]):
                    failed = True
                    reasons.append(f"CTWD {waypoint.ctwd_error_m * 1000:.2f} mm")
                angle_limit = np.deg2rad(float(self.cfg["planner"]["angle_tolerance_deg"]))
                if abs(waypoint.work_angle_error_rad) > angle_limit:
                    failed = True
                    reasons.append(f"work angle {np.rad2deg(waypoint.work_angle_error_rad):.2f}°")
                if abs(waypoint.travel_angle_error_rad) > angle_limit:
                    failed = True
                    reasons.append(f"travel angle {np.rad2deg(waypoint.travel_angle_error_rad):.2f}°")
                if waypoint.collisions:
                    reasons.append(f"{len(waypoint.collisions)} contact(s)")
                rows.append(f"  WP {waypoint.index}: {'FAIL' if failed else 'PASS'}"
                            + (f" — {', '.join(reasons)}" if reasons else ""))
        if not sequence.success and not any(p.reason == sequence.reason for p in sequence.seam_plans):
            rows.append(sequence.reason or "Sequence planning failed")
        if sequence.success:
            rows.append(f"{sum(len(plan.trajectory or []) for plan in sequence.seam_plans)} timed weld samples")
        self.panel.set_validation("\n".join(rows))

    def _validate_current_plan(self):
        if self.app_state.plan_stale or not self.app_state.current_plan:
            return False, "Plan is stale or missing. Re-plan before welding."
        sequence = self.app_state.current_plan["sequence"]
        if self.scene.selected_id != self.app_state.current_plan["instance_id"]:
            return False, "The plan belongs to another instance. Select it or re-plan."
        if not sequence.success:
            return False, sequence.reason or "Planner reported a failure."
        for seam_index, plan in enumerate(sequence.seam_plans):
            if not plan.success:
                return False, f"Seam {seam_index + 1} failed validation: {plan.reason}"
            for waypoint in plan.waypoints:
                if waypoint.collisions:
                    hit = waypoint.collisions[0]
                    return False, f"Seam {seam_index + 1}, waypoint {waypoint.index}: collision {hit}"
        return True, "All planned seam waypoints passed planner validation."

    def weld_selected(self):
        valid, reason = self._validate_current_plan()
        if not valid:
            self.panel.set_validation(reason)
            self.panel.set_plan_controls(False, False)
            return
        self.panel.set_validation(reason + " Starting simulation playback.")
        self._playback_action("play")

    def _build_playback_samples(self, sequence):
        dt = float(self.cfg["planner"]["trajectory_dt_s"])
        joint_speed = float(self.cfg["planner"].get("playback_joint_speed_rad_s", 0.8))
        samples = []
        now = 0.0

        def append_joint_path(path):
            nonlocal now
            values = [np.asarray(q, float) for q in (path or [])]
            for q0, q1 in zip(values, values[1:]):
                duration = max(dt, float(np.max(np.abs(q1 - q0))) / joint_speed)
                count = max(1, int(np.ceil(duration / dt)))
                for index in range(1, count + 1):
                    fraction = index / count
                    now += duration / count
                    samples.append({"time_s": now, "q": (1 - fraction) * q0 + fraction * q1})

        for index, plan in enumerate(sequence.seam_plans):
            append_joint_path(plan.approach_path)
            if plan.trajectory:
                for sample in plan.trajectory:
                    q = np.asarray(sample["q"], float)
                    local_time = float(sample["time_s"])
                    if samples and np.linalg.norm(samples[-1]["q"] - q) < 1e-10:
                        samples[-1] = {"time_s": now + local_time, "q": q}
                    else:
                        samples.append({"time_s": now + local_time, "q": q})
                now = samples[-1]["time_s"]
            append_joint_path(plan.retract_path)
            if index < len(sequence.transition_paths):
                append_joint_path(sequence.transition_paths[index])
        if not samples and sequence.seam_plans:
            start = sequence.seam_plans[0].approach_q
            if start is not None:
                samples.append({"time_s": 0.0, "q": np.asarray(start, float)})
        if samples:
            first = sequence.seam_plans[0].approach_q
            if first is not None and samples[0]["time_s"] > 0:
                samples.insert(0, {"time_s": 0.0, "q": np.asarray(first, float)})
        return samples

    def _playback_action(self, action: str):
        if action == "stop":
            self._playback_timer.stop()
            self._playback_started_at = None
            self._playback_time_s = 0.0
            if self._playback_samples:
                self._set_playback_time(0.0)
            self._restore_rotation_gizmo()
            return
        if action == "pause":
            if self._playback_started_at is not None:
                self._playback_time_s = self._current_playback_time()
                self._playback_started_at = None
                self._playback_timer.stop()
                self._set_playback_time(self._playback_time_s)
                self._restore_rotation_gizmo()
            return
        valid, reason = self._validate_current_plan()
        if not valid or not self._playback_samples:
            self.panel.set_validation(reason if not valid else "No timed trajectory is available.")
            return
        self._playback_start_offset = self._playback_time_s
        self._playback_started_at = time.perf_counter()
        self.viewport.hide_rotation_gizmo()
        self._playback_timer.start()

    def _restore_rotation_gizmo(self):
        if self.panel.current_step != 3 or self.panel.reorient_mode.currentIndex() != 1:
            return
        p_tcp, R_world_tcp = tcp_pose(self.model, self.data.qpos.copy())
        offset_world = Rotation.from_euler(
            "xyz", self.panel.orientation_offset_rpy_deg(), degrees=True).as_matrix()
        self.viewport.set_rotation_gizmo(p_tcp, R_world_tcp, offset_world)

    def _current_playback_time(self):
        if self._playback_started_at is None:
            return self._playback_time_s
        return min(self._playback_duration_s,
                   self._playback_start_offset +
                   (time.perf_counter() - self._playback_started_at) * self._playback_speed)

    def _advance_playback(self):
        self._set_playback_time(self._current_playback_time())
        if self._playback_time_s >= self._playback_duration_s:
            self._playback_timer.stop()
            self._playback_started_at = None
            self._restore_rotation_gizmo()

    def _set_playback_speed(self, speed: float):
        current = self._current_playback_time()
        self._playback_speed = float(speed)
        if self._playback_started_at is not None:
            self._playback_start_offset = current
            self._playback_started_at = time.perf_counter()

    def _seek_playback(self, time_s: float):
        self._playback_timer.stop()
        self._playback_started_at = None
        self._set_playback_time(float(time_s))

    def _set_ghost(self, enabled: bool):
        if not self._playback_samples:
            return
        sample = self._playback_samples[-1] if enabled else self._playback_samples[0]
        self.viewport.set_ghost_pose(sample["q"], bool(enabled))

    def _set_playback_time(self, time_s: float):
        if not self._playback_samples:
            return
        self._playback_time_s = max(0.0, min(self._playback_duration_s, float(time_s)))
        times = np.asarray([sample["time_s"] for sample in self._playback_samples], float)
        right = int(np.searchsorted(times, self._playback_time_s, side="right"))
        if right <= 0:
            q = self._playback_samples[0]["q"]
        elif right >= len(times):
            q = self._playback_samples[-1]["q"]
        else:
            left = right - 1
            fraction = (self._playback_time_s - times[left]) / max(times[right] - times[left], 1e-9)
            q = ((1 - fraction) * self._playback_samples[left]["q"] +
                 fraction * self._playback_samples[right]["q"])
        self.data.qpos[:len(q)] = q
        mujoco.mj_forward(self.model, self.data)
        hits = collision_report(self.model, q)
        if hits:
            self._playback_timer.stop()
            self._playback_started_at = None
            instance_ids = [hit["instance_id"] for hit in hits if hit.get("instance_id")]
            if not instance_ids:
                workpiece_ids = [hit.get("workpiece_id") for hit in hits if hit.get("workpiece_id")]
                instance_ids = [instance.id for instance in self.scene.instances.values()
                                if instance.workpiece_id in workpiece_ids]
            if instance_ids:
                self.select_instance(instance_ids[0])
            self.panel.set_validation(f"Playback stopped on contact: {hits[0]}")
            self._restore_rotation_gizmo()
        self.viewport.update_robot_pose(q)
        self.panel.set_playback_time(self._playback_time_s)

    def _render_tick(self):
        started = time.perf_counter()
        self.viewport.update_robot_pose(self.data.qpos[:6])
        self.viewport.plotter.render()
        self._frame_times.append(time.perf_counter())
        now = self._frame_times[-1]
        while self._frame_times and now - self._frame_times[0] > 1.0:
            self._frame_times.popleft()
        if len(self._frame_times) >= 2:
            elapsed = self._frame_times[-1] - self._frame_times[0]
            if elapsed > 0:
                self.measured_fps = (len(self._frame_times) - 1) / elapsed
        if now - self._fps_report_time > 1.0:
            self._fps_report_time = now
            self.statusBar().showMessage(
                f"{self._status_context} · Viewport {self.measured_fps:.1f} FPS · MuJoCo-backed scene")

    def closeEvent(self, event):
        self._preview_timer.stop()
        self.render_timer.stop()
        self._playback_timer.stop()
        if self._active_worker is not None:
            self._active_worker.cancel()
        for editor in self._cad_editors.values():
            editor.close()
        self.viewport.close()
        super().closeEvent(event)


def create_window(state: AppState | Scene | None = None,
                  config_path: Path | None = None):
    return WeldItWindow(state, config_path)
