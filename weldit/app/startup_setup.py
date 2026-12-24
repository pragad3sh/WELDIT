"""Pre-run workcell setup for the simulated parts on the table."""
from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import numpy as np
from PySide6.QtWidgets import (QComboBox, QDialog, QFileDialog, QFormLayout,
                               QHBoxLayout, QLabel, QPushButton, QSpinBox,
                               QVBoxLayout, QInputDialog)
import trimesh

from weldit.core.cad_import import import_part
from weldit.core.scene import Scene, SimulatedWorkpiece
from weldit.core.workpiece_placement import (validate_workpiece_placement,
                                             workpiece_pose, world_mesh_bounds)
from .demo_scene import ROOT


def build_setup_scene(source: Path, units: str, count: int, cfg: dict) -> Scene:
    """Import one catalog design and place a requested number of physical copies."""
    design, _extents = import_part(
        Path(source), ROOT, units,
        float(cfg["parts"]["min_size_m"]), float(cfg["parts"]["max_size_m"]))
    mesh = trimesh.load(ROOT / Path(design.mesh_path), force="mesh", process=False)
    table = cfg["table"]
    zone = table["usable_zone_world_m"]
    center_x = 0.5 * (float(zone["x"][0]) + float(zone["x"][1]))
    center_y = 0.5 * (float(zone["y"][0]) + float(zone["y"][1]))
    base_pose = workpiece_pose(mesh, center_x, center_y, 0.0,
                               float(table["height_m"]), stable_resting_pose=False)
    base_bounds = world_mesh_bounds(mesh, base_pose)
    half_size = 0.5 * (base_bounds[1, :2] - base_bounds[0, :2])
    gap = float(cfg.get("workpieces", {}).get("minimum_gap_m", 0.04))
    step = 2.0 * half_size + gap
    x_min = float(zone["x"][0]) + half_size[0]
    x_max = float(zone["x"][1]) - half_size[0]
    y_min = float(zone["y"][0]) + half_size[1]
    y_max = float(zone["y"][1]) - half_size[1]
    if x_min > x_max or y_min > y_max:
        raise ValueError("This part is larger than the configured usable table zone")
    xs = np.arange(x_min, x_max + step[0] * 0.25, max(step[0], 0.01))
    ys = np.arange(y_min, y_max + step[1] * 0.25, max(step[1], 0.01))
    centers = sorted(((float(x), float(y)) for y in ys for x in xs),
                     key=lambda xy: ((xy[0] - center_x) ** 2 + (xy[1] - center_y) ** 2,
                                     xy[1], xy[0]))

    scene = Scene()
    scene.add_design(design)
    bounds_so_far = []
    poses = []
    base_bounds_center = 0.5 * (base_bounds[0, :2] + base_bounds[1, :2])
    for x_world_m, y_world_m in centers:
        T_world_part = base_pose.copy()
        T_world_part[0, 3] += x_world_m - base_bounds_center[0]
        T_world_part[1, 3] += y_world_m - base_bounds_center[1]
        try:
            bounds = validate_workpiece_placement(
                mesh, T_world_part, zone, float(table["height_m"]), bounds_so_far, gap)
        except ValueError:
            continue
        poses.append(T_world_part)
        bounds_so_far.append(bounds)
        if len(poses) == int(count):
            break
    if len(poses) != int(count):
        raise ValueError(f"Only {len(poses)} copy/copies fit in the usable zone; requested {count}")
    for pose in poses:
        scene.add_workpiece(SimulatedWorkpiece(
            uuid4().hex[:12], design.mesh_hash, pose.tolist()))
    return scene


class WorkcellSetupDialog(QDialog):
    """Choose the physical workpiece and copy count before building MuJoCo."""

    def __init__(self, cfg: dict, parent=None):
        super().__init__(parent)
        self.cfg = cfg
        self.scene: Scene | None = None
        self._custom_source: Path | None = None
        self._custom_units = str(cfg["cad"].get("default_stl_units", "m"))
        self.setWindowTitle("WeldIt · Table setup")
        self.setMinimumWidth(520)
        self.setStyleSheet("""
            QDialog { background:#192630; color:#e1eaf0; }
            QLabel { color:#e1eaf0; }
            QComboBox,QSpinBox,QPushButton { background:#2a3e4c; color:#e1eaf0;
                border:1px solid #557185; padding:7px; }
            QPushButton:hover { background:#3a586b; }
        """)
        layout = QVBoxLayout(self)
        title = QLabel("Set up the simulated table")
        title.setStyleSheet("font-size:20px;font-weight:700")
        layout.addWidget(title)
        layout.addWidget(QLabel("Choose one part design and how many copies to place."))
        form = QFormLayout()
        self.part_combo = QComboBox()
        catalog = cfg.get("startup_setup", {}).get(
            "catalog_parts", ["t_joint", "l_bracket", "box_hole"])
        for part_name in catalog:
            path = ROOT / "assets" / "parts" / f"{part_name}.stl"
            if path.is_file():
                label = part_name.replace("_", " ").title()
                self.part_combo.addItem(label, str(path))
        form.addRow("Part", self.part_combo)
        self.count = QSpinBox()
        self.count.setRange(1, int(cfg.get("startup_setup", {}).get("max_workpieces", 12)))
        self.count.setValue(1)
        form.addRow("Copies", self.count)
        layout.addLayout(form)
        import_row = QHBoxLayout()
        self.import_button = QPushButton("Choose another part…")
        self.import_button.clicked.connect(self._choose_custom_part)
        import_row.addWidget(self.import_button)
        self.custom_status = QLabel("")
        self.custom_status.setWordWrap(True)
        import_row.addWidget(self.custom_status, 1)
        self.custom_status.hide()
        layout.addLayout(import_row)
        self.feedback = QLabel("")
        self.feedback.setWordWrap(True)
        self.feedback.setStyleSheet("color:#ffaf78")
        layout.addWidget(self.feedback)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.start_button = QPushButton("Start simulation")
        self.cancel_button = QPushButton("Cancel")
        self.start_button.clicked.connect(self._start)
        self.cancel_button.clicked.connect(self.reject)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.start_button)
        layout.addLayout(buttons)

    def _choose_custom_part(self):
        filename, _ = QFileDialog.getOpenFileName(
            self, "Choose table part", str(ROOT), "Part models (*.stl *.step *.stp)")
        if not filename:
            return
        source = Path(filename)
        units = str(self.cfg["cad"].get("default_stl_units", "m"))
        if source.suffix.lower() == ".stl":
            units, accepted = QInputDialog.getItem(
                self, "STL units", "Coordinates in this STL are in", ["m", "mm"],
                0 if units == "m" else 1, False)
            if not accepted:
                return
        if self._custom_source is not None:
            old_index = self.part_combo.findData(str(self._custom_source))
            if old_index >= 0:
                self.part_combo.removeItem(old_index)
        self._custom_source = source
        self._custom_units = units
        self.part_combo.addItem(f"{source.stem} · custom", str(source))
        self.part_combo.setCurrentIndex(self.part_combo.count() - 1)
        self.custom_status.setText(f"Table part: {source.name}")
        self.custom_status.show()

    def _start(self):
        source = self._custom_source if self.part_combo.currentIndex() == self.part_combo.count() - 1 \
            and self._custom_source is not None else Path(str(self.part_combo.currentData()))
        units = self._custom_units if self._custom_source == source else "m"
        try:
            self.scene = build_setup_scene(source, units, self.count.value(), self.cfg)
        except Exception as error:
            self.feedback.setText(str(error))
            return
        self.accept()
