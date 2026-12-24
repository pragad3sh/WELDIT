"""Four-stage, minimal workflow controls for WeldIt."""
from __future__ import annotations

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
    QListWidget, QListWidgetItem, QPushButton, QProgressBar, QSlider,
    QStackedWidget, QVBoxLayout, QWidget,
)

from .scan_panel import ScanPanel
from .scene_setup_panel import SceneSetupPanel
from .drawing_panel import DrawingPanel


class SidePanel(QWidget):
    upload_requested = Signal()
    match_requested = Signal()
    candidate_selected = Signal(int)
    candidate_accept_requested = Signal()
    manual_place_requested = Signal()
    pose_changed = Signal(object)
    instance_selected = Signal(object)
    plan_requested = Signal()
    cancel_requested = Signal()
    weld_requested = Signal()
    playback_requested = Signal(str)
    playback_seek = Signal(float)
    playback_speed_changed = Signal(float)
    ghost_changed = Signal(bool)
    orientation_changed = Signal()
    view_preset_requested = Signal(str)
    layer_changed = Signal(str, bool)
    sketch_requested = Signal()
    next_requested = Signal()
    previous_requested = Signal()
    step_changed = Signal(int)

    STEP_NAMES = ("RGB-D scan", "Part and seam", "Sync", "Plan and playback")

    def __init__(self, cfg: dict, parent=None):
        super().__init__(parent)
        self.cfg = cfg
        self.candidate_count = 0
        self.duration_s = 0.0
        self.current_step = 0
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 10)
        outer.setSpacing(10)

        title = QLabel("WELDIT")
        title.setStyleSheet("font-size:20px;font-weight:700;color:#233746")
        outer.addWidget(title)
        self.step_title = QLabel("")
        self.step_title.setStyleSheet("font-size:16px;font-weight:600;color:#294252")
        outer.addWidget(self.step_title)

        self.pages = QStackedWidget(self)
        self._make_scan_page()
        self._make_part_page()
        self._make_sync_page()
        self._make_plan_page()
        outer.addWidget(self.pages, 1)

        self.feedback = QLabel("")
        self.feedback.setWordWrap(True)
        self.feedback.setMinimumHeight(28)
        outer.addWidget(self.feedback)
        navigation = QHBoxLayout()
        self.previous_button = QPushButton("← Previous")
        self.next_button = QPushButton("Next →")
        self.previous_button.clicked.connect(self.previous_requested.emit)
        self.next_button.clicked.connect(self.next_requested.emit)
        navigation.addWidget(self.previous_button)
        navigation.addStretch(1)
        navigation.addWidget(self.next_button)
        self.navigation_widget = QWidget(self)
        self.navigation_widget.setObjectName("workflowNavigation")
        self.navigation_widget.setStyleSheet(
            "QWidget#workflowNavigation { background: #eef2f4; border-top: 1px solid #c9d3d8; }")
        navigation_widget_layout = QHBoxLayout(self.navigation_widget)
        navigation_widget_layout.setContentsMargins(12, 9, 12, 9)
        navigation_widget_layout.addLayout(navigation)
        self.set_step(0)
        self.set_next_enabled(False)
        self.set_plan_controls(False, False)

    def _make_scan_page(self):
        page = QWidget(self.pages)
        layout = QVBoxLayout(page)
        self.scan_panel = ScanPanel(self.cfg, page)
        layout.addWidget(self.scan_panel)
        layout.addStretch(1)
        self.pages.addWidget(page)

    def _make_part_page(self):
        page = QWidget(self.pages)
        layout = QVBoxLayout(page)
        self.upload_button = QPushButton("Upload part model…", page)
        self.upload_button.clicked.connect(self.upload_requested.emit)
        layout.addWidget(self.upload_button)
        self.upload_status = QLabel("Upload the CAD model for the part on the table.", page)
        self.upload_status.setWordWrap(True)
        layout.addWidget(self.upload_status)
        self.sketch_button = QPushButton("Open CAD sketch…", page)
        self.sketch_button.setEnabled(False)
        self.sketch_button.clicked.connect(self.sketch_requested.emit)
        layout.addWidget(self.sketch_button)
        layout.addStretch(1)
        self.pages.addWidget(page)

    def _make_sync_page(self):
        page = QWidget(self.pages)
        layout = QVBoxLayout(page)
        self.match_button = QPushButton("Sync part to RGB-D scan", page)
        self.match_button.clicked.connect(self.match_requested.emit)
        layout.addWidget(self.match_button)
        self.candidate_status = QLabel("Run Sync to compare the uploaded CAD with the scan.", page)
        self.candidate_status.setWordWrap(True)
        layout.addWidget(self.candidate_status)
        self.sync_frame_note = QLabel("Axes: robot base in world · aligned part origin", page)
        self.sync_frame_note.setStyleSheet("color:#536b78;font-size:11px")
        layout.addWidget(self.sync_frame_note)
        self.candidate_list = QListWidget(page)
        self.candidate_list.setMinimumHeight(130)
        self.candidate_list.currentRowChanged.connect(self.candidate_selected.emit)
        layout.addWidget(self.candidate_list)
        candidate_nav = QHBoxLayout()
        self.previous_candidate = QPushButton("Previous candidate", page)
        self.next_candidate = QPushButton("Next candidate", page)
        self.previous_candidate.clicked.connect(self._previous_candidate)
        self.next_candidate.clicked.connect(self._next_candidate)
        candidate_nav.addWidget(self.previous_candidate)
        candidate_nav.addWidget(self.next_candidate)
        layout.addLayout(candidate_nav)

        self.pose_group = QGroupBox("Fine pose adjustment", page)
        pose_layout = QVBoxLayout(self.pose_group)
        self.pose_toggle = QPushButton("Show pose controls", self.pose_group)
        self.pose_toggle.setCheckable(True)
        self.pose_controls_panel = QWidget(self.pose_group)
        pose_form = QFormLayout(self.pose_controls_panel)
        self.pose_controls = {}
        limits = self.cfg["ui"].get("manual_pose_limits", {})
        for key, label, low, high, suffix in (
                ("x", "X", -1500, 1500, " mm"),
                ("y", "Y", -1000, 1000, " mm"),
                ("z", "Z", -500, 1500, " mm"),
                ("rx", "Rx", -180, 180, "°"),
                ("ry", "Ry", -180, 180, "°"),
                ("rz", "Rz", -180, 180, "°")):
            spin = QDoubleSpinBox(self.pose_group)
            spin.setRange(*limits.get(key, (low, high)))
            spin.setSingleStep(1.0 if key in {"x", "y", "z"} else 0.1)
            spin.setDecimals(1)
            spin.setSuffix(suffix)
            spin.valueChanged.connect(self._emit_pose)
            self.pose_controls[key] = spin
            pose_form.addRow(label, spin)
        self.pose_controls_panel.setVisible(False)
        self.pose_toggle.toggled.connect(self.pose_controls_panel.setVisible)
        self.pose_toggle.toggled.connect(lambda visible: self.pose_toggle.setText(
            "Hide pose controls" if visible else "Show pose controls"))
        pose_layout.addWidget(self.pose_toggle)
        pose_layout.addWidget(self.pose_controls_panel)
        layout.addWidget(self.pose_group)
        actions = QHBoxLayout()
        self.accept_button = QPushButton("Accept selected candidate", page)
        self.manual_button = QPushButton("Manual placement…", page)
        self.accept_button.clicked.connect(self.candidate_accept_requested.emit)
        self.manual_button.clicked.connect(self.manual_place_requested.emit)
        actions.addWidget(self.accept_button)
        actions.addWidget(self.manual_button)
        layout.addLayout(actions)
        self.pages.addWidget(page)
        self.set_candidates([], "Run Sync to compare the uploaded CAD with the scan.")

    def _make_plan_page(self):
        page = QWidget(self.pages)
        layout = QVBoxLayout(page)
        instance_group = QGroupBox("Matched parts", page)
        instance_layout = QVBoxLayout(instance_group)
        self.instance_list = QListWidget(instance_group)
        self.instance_list.setMinimumHeight(100)
        self.instance_list.currentRowChanged.connect(self._instance_row_changed)
        instance_layout.addWidget(self.instance_list)
        self.selection_status = QLabel("Select a matched part to plan its seam.", instance_group)
        self.selection_status.setWordWrap(True)
        instance_layout.addWidget(self.selection_status)
        layout.addWidget(instance_group)

        metric_group = QGroupBox("Seam check", page)
        metric_layout = QVBoxLayout(metric_group)
        self.seam_metrics = QLabel("No seam selected.", metric_group)
        self.seam_metrics.setWordWrap(True)
        metric_layout.addWidget(self.seam_metrics)
        layout.addWidget(metric_group)

        plan_group = QGroupBox("Motion", page)
        plan_layout = QVBoxLayout(plan_group)
        plan_buttons = QHBoxLayout()
        self.plan_button = QPushButton("Plan", plan_group)
        self.cancel_button = QPushButton("Cancel", plan_group)
        self.weld_button = QPushButton("Weld", plan_group)
        self.plan_button.clicked.connect(self.plan_requested.emit)
        self.cancel_button.clicked.connect(self.cancel_requested.emit)
        self.weld_button.clicked.connect(self.weld_requested.emit)
        for button in (self.plan_button, self.cancel_button, self.weld_button):
            plan_buttons.addWidget(button)
        plan_layout.addLayout(plan_buttons)
        reorient_form = QFormLayout()
        self.reorient_mode = QComboBox(plan_group)
        self.reorient_mode.addItems(["Planned orientation", "Reorient entire seam"])
        reorient_form.addRow("Reorient", self.reorient_mode)
        self.reorient_controls = {}
        angle_limit = float(self.cfg["ui"].get("reorientation_limit_deg", 180.0))
        angle_step = float(self.cfg["ui"].get("reorientation_step_deg", 1.0))
        for axis in ("rx", "ry", "rz"):
            control = QDoubleSpinBox(plan_group)
            control.setRange(-angle_limit, angle_limit)
            control.setDecimals(1)
            control.setSingleStep(angle_step)
            control.setSuffix("°")
            control.setEnabled(False)
            self.reorient_controls[axis] = control
            reorient_form.addRow(axis.upper(), control)
        self.reorient_mode.currentIndexChanged.connect(self._on_reorient_mode_changed)
        for control in self.reorient_controls.values():
            control.valueChanged.connect(lambda _value: self.orientation_changed.emit())
        self.gizmo_hint = QLabel("Drag the rotation handles at the TCP to adjust the torch.", plan_group)
        self.gizmo_hint.setWordWrap(True)
        self.gizmo_hint.setVisible(False)
        reorient_form.addRow(self.gizmo_hint)
        self.reorient_mode.currentIndexChanged.connect(
            lambda index: self.gizmo_hint.setVisible(int(index) == 1))
        plan_layout.addLayout(reorient_form)
        self.progress = QProgressBar(plan_group)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        plan_layout.addWidget(self.progress)
        self.validation = QLabel("No plan", plan_group)
        self.validation.setWordWrap(True)
        self.validation.setMaximumHeight(120)
        plan_layout.addWidget(self.validation)
        playback = QHBoxLayout()
        self.play_button = QPushButton("Play", plan_group)
        self.pause_button = QPushButton("Pause", plan_group)
        self.stop_button = QPushButton("Stop", plan_group)
        self.play_button.clicked.connect(lambda: self.playback_requested.emit("play"))
        self.pause_button.clicked.connect(lambda: self.playback_requested.emit("pause"))
        self.stop_button.clicked.connect(lambda: self.playback_requested.emit("stop"))
        for button in (self.play_button, self.pause_button, self.stop_button):
            playback.addWidget(button)
        plan_layout.addLayout(playback)
        self.scrubber = QSlider(Qt.Orientation.Horizontal, plan_group)
        self.scrubber.setRange(0, 1000)
        self.scrubber.valueChanged.connect(self._seek)
        plan_layout.addWidget(self.scrubber)
        speed_row = QHBoxLayout()
        speed_row.addWidget(QLabel("Speed", plan_group))
        self.speed = QDoubleSpinBox(plan_group)
        self.speed.setRange(0.25, 4.0)
        self.speed.setSingleStep(0.25)
        self.speed.setValue(float(self.cfg["ui"].get("playback_speed_default", 1.0)))
        self.speed.setSuffix("×")
        self.speed.valueChanged.connect(self.playback_speed_changed.emit)
        speed_row.addWidget(self.speed)
        self.ghost = QCheckBox("Ghost end pose", plan_group)
        self.ghost.toggled.connect(self.ghost_changed.emit)
        speed_row.addWidget(self.ghost)
        plan_layout.addLayout(speed_row)
        layout.addWidget(plan_group)
        layout.addStretch(1)
        self.pages.addWidget(page)

        # Legacy inline drawing and scene controls remain available to code and
        # test helpers, but they are not part of the normal workflow UI.
        self.scene_setup = SceneSetupPanel(self.cfg, self)
        self.scene_setup.hide()
        self.drawing = DrawingPanel(self.cfg, self)
        self.inline_drawing_toggle = QCheckBox("Show previous inline drawing controls", self)
        self.inline_drawing_toggle.setChecked(False)
        self.inline_drawing_toggle.toggled.connect(self.drawing.setVisible)
        self.inline_drawing_toggle.hide()
        self.drawing.setVisible(False)

    def _on_reorient_mode_changed(self, index):
        self._toggle_reorient_controls(index)
        if hasattr(self, "gizmo_hint"):
            self.gizmo_hint.setVisible(int(index) == 1)
        if int(index) == 1:
            blockers = [QSignalBlocker(control) for control in self.reorient_controls.values()]
            for control in self.reorient_controls.values():
                control.setValue(0.0)
            del blockers
        self.orientation_changed.emit()

    def _toggle_reorient_controls(self, index):
        for control in self.reorient_controls.values():
            control.setEnabled(int(index) == 1)

    def orientation_offset_rpy_deg(self):
        if self.reorient_mode.currentIndex() == 0:
            return (0.0, 0.0, 0.0)
        return tuple(self.reorient_controls[axis].value() for axis in ("rx", "ry", "rz"))

    def set_step(self, index: int):
        self.current_step = max(0, min(int(index), len(self.STEP_NAMES) - 1))
        self.pages.setCurrentIndex(self.current_step)
        self.step_title.setText(f"{self.current_step + 1} / {len(self.STEP_NAMES)}  ·  "
                                f"{self.STEP_NAMES[self.current_step]}")
        self.previous_button.setEnabled(self.current_step > 0)
        self.next_button.setVisible(self.current_step < len(self.STEP_NAMES) - 1)
        self.set_feedback("")
        self.step_changed.emit(self.current_step)

    def set_next_enabled(self, enabled: bool):
        self.next_button.setEnabled(bool(enabled) and
                                    self.current_step < len(self.STEP_NAMES) - 1)

    def set_feedback(self, message: str, error: bool = False):
        self.feedback.setText(str(message))
        self.feedback.setStyleSheet("color:#b42318;font-weight:600" if error else
                                    "color:#3b5564")

    def _emit_pose(self, *_):
        self.pose_changed.emit({key: control.value() for key, control in self.pose_controls.items()})

    def set_pose(self, T_world_part):
        from scipy.spatial.transform import Rotation
        import numpy as np
        T = np.asarray(T_world_part, float)
        rpy = Rotation.from_matrix(T[:3, :3]).as_euler("xyz", degrees=True)
        values = {"x": T[0, 3] * 1000, "y": T[1, 3] * 1000,
                  "z": T[2, 3] * 1000, "rx": rpy[0], "ry": rpy[1], "rz": rpy[2]}
        for key, value in values.items():
            control = self.pose_controls[key]
            control.blockSignals(True)
            control.setValue(float(value))
            control.blockSignals(False)

    def pose_matrix(self):
        import numpy as np
        from scipy.spatial.transform import Rotation
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler(
            "xyz", [self.pose_controls[key].value() for key in ("rx", "ry", "rz")],
            degrees=True).as_matrix()
        T[:3, 3] = [self.pose_controls[key].value() / 1000
                    for key in ("x", "y", "z")]
        return T

    def set_candidates(self, candidates, summary: str):
        self.candidate_list.blockSignals(True)
        self.candidate_list.clear()
        self.candidate_count = len(candidates)
        for index, candidate in enumerate(candidates):
            item = QListWidgetItem(candidate["label"])
            item.setData(Qt.ItemDataRole.UserRole, index)
            self.candidate_list.addItem(item)
        self.candidate_list.blockSignals(False)
        self.candidate_status.setText(summary)
        self.accept_button.setEnabled(bool(candidates))
        self.previous_candidate.setEnabled(len(candidates) > 1)
        self.next_candidate.setEnabled(len(candidates) > 1)
        self.manual_button.hide()
        if candidates:
            self.candidate_list.setCurrentRow(0)

    def _previous_candidate(self):
        if self.candidate_count:
            self.candidate_list.setCurrentRow(
                (self.candidate_list.currentRow() - 1) % self.candidate_count)

    def _next_candidate(self):
        if self.candidate_count:
            self.candidate_list.setCurrentRow(
                (self.candidate_list.currentRow() + 1) % self.candidate_count)

    def set_instances(self, instances, selected_id: str | None,
                      design_names: dict[str, str] | None = None):
        design_names = design_names or {}
        current_ids = [self.instance_list.item(row).data(Qt.ItemDataRole.UserRole)
                       for row in range(self.instance_list.count())]
        desired_ids = [instance.id for instance in instances]
        if current_ids != desired_ids:
            self.instance_list.blockSignals(True)
            self.instance_list.clear()
            for instance in instances:
                name = design_names.get(instance.design_hash, instance.design_hash[:10])
                physical = (f"workpiece {instance.workpiece_id[:8]}"
                            if getattr(instance, "workpiece_id", None) else "draw-only")
                item = QListWidgetItem(f"{name} · {physical}")
                item.setData(Qt.ItemDataRole.UserRole, instance.id)
                self.instance_list.addItem(item)
            self.instance_list.blockSignals(False)
        row = next((index for index, instance in enumerate(instances)
                    if instance.id == selected_id), -1)
        self.instance_list.blockSignals(True)
        self.instance_list.setCurrentRow(row)
        self.instance_list.blockSignals(False)

    def _instance_row_changed(self, row: int):
        item = self.instance_list.item(row) if row >= 0 else None
        self.instance_selected.emit(item.data(Qt.ItemDataRole.UserRole) if item else None)

    def set_selection_status(self, text: str):
        self.selection_status.setText(text)

    def set_seam_metrics(self, surface_distance_mm=None, wire_tip_to_seam_mm=None,
                         contact_tip_to_work_mm=None, expected_arc_mm=None,
                         expected_ctwd_mm=None):
        if surface_distance_mm is None:
            self.seam_metrics.setText("No seam selected.")
            return
        text = f"Max distance to surface: {surface_distance_mm:.3f} mm"
        if wire_tip_to_seam_mm is None or contact_tip_to_work_mm is None:
            if expected_arc_mm is not None:
                text += f" · wire tip to seam: {expected_arc_mm:.1f} mm configured"
            if expected_ctwd_mm is not None:
                text += f" · contact tip to work: {expected_ctwd_mm:.1f} mm configured"
        else:
            text += f" · wire tip to seam: {wire_tip_to_seam_mm:.2f} mm"
            text += f" · contact tip to work: {contact_tip_to_work_mm:.2f} mm"
        self.seam_metrics.setText(text)

    def set_candidate_detail(self, text: str):
        self.candidate_status.setText(text)

    def set_plan_controls(self, planning: bool, ready: bool):
        self.reorient_mode.setEnabled(not planning)
        self._toggle_reorient_controls(0 if planning else self.reorient_mode.currentIndex())
        self.plan_button.setEnabled(not planning)
        self.cancel_button.setEnabled(planning)
        self.weld_button.setEnabled(ready and not planning)

    def set_progress(self, phase: str, completed: int, total: int):
        fraction = completed / total if total else 0.0
        self.progress.setValue(int(100 * max(0.0, min(1.0, fraction))))
        self.progress.setFormat(f"{phase} · {completed}/{total}")

    def set_validation(self, text: str):
        self.validation.setText(text)

    def set_duration(self, duration_s: float):
        self.duration_s = max(0.0, float(duration_s))
        self.scrubber.blockSignals(True)
        self.scrubber.setValue(0)
        self.scrubber.blockSignals(False)

    def set_playback_time(self, time_s: float):
        value = int(1000 * max(0.0, min(1.0, time_s / self.duration_s))) if self.duration_s else 0
        self.scrubber.blockSignals(True)
        self.scrubber.setValue(value)
        self.scrubber.blockSignals(False)

    def _seek(self, value: int):
        if self.duration_s > 0:
            self.playback_seek.emit(self.duration_s * float(value) / 1000)
