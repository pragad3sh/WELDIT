"""Controls for physical simulated workpieces, separate from sync instances."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout,
    QLabel, QListWidget, QListWidgetItem, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)


class SceneSetupPanel(QWidget):
    design_changed = Signal(str)
    add_requested = Signal()
    random_requested = Signal()
    delete_requested = Signal()
    reset_requested = Signal()
    workpiece_selected = Signal(str)
    snap_changed = Signal(bool)

    def __init__(self, cfg: dict, parent=None):
        super().__init__(parent)
        self.cfg = cfg
        self._instances = []
        outer = QVBoxLayout(self)
        group = QGroupBox("Scene setup · simulated workpieces")
        layout = QVBoxLayout(group)
        self.design_combo = QComboBox()
        self.design_combo.currentIndexChanged.connect(self._design_changed)
        layout.addWidget(QLabel("Physical parts on the table"))
        layout.addWidget(self.design_combo)
        form = QFormLayout()
        self.x_mm = self._number(-1500, 1500, 1.0, " mm")
        self.y_mm = self._number(-1000, 1000, 1.0, " mm")
        self.yaw_deg = self._number(-180, 180, 1.0, "°")
        zone = cfg["table"]["usable_zone_world_m"]
        self.x_mm.setValue(0.5 * (float(zone["x"][0]) + float(zone["x"][1])) * 1000)
        self.y_mm.setValue(0.5 * (float(zone["y"][0]) + float(zone["y"][1])) * 1000)
        self.copy_count = QSpinBox()
        self.copy_count.setRange(1, 12)
        self.copy_count.setValue(1)
        form.addRow("X", self.x_mm)
        form.addRow("Y", self.y_mm)
        form.addRow("Yaw", self.yaw_deg)
        form.addRow("Copies", self.copy_count)
        layout.addLayout(form)
        self.stable_rest = QCheckBox("Stable resting pose")
        self.stable_rest.setToolTip("Rotate the CAD onto a convex-hull support face before placing it.")
        layout.addWidget(self.stable_rest)
        row = QHBoxLayout()
        self.add_button = QPushButton("Add workpiece(s)")
        self.random_button = QPushButton("Random pose")
        self.add_button.clicked.connect(self.add_requested.emit)
        self.random_button.clicked.connect(self.random_requested.emit)
        row.addWidget(self.add_button)
        row.addWidget(self.random_button)
        layout.addLayout(row)
        self.workpiece_list = QListWidget()
        self.workpiece_list.setMinimumHeight(72)
        self.workpiece_list.currentRowChanged.connect(self._workpiece_row_changed)
        layout.addWidget(self.workpiece_list)
        row = QHBoxLayout()
        self.delete_button = QPushButton("Delete selected workpiece")
        self.reset_button = QPushButton("Reset table")
        self.delete_button.clicked.connect(self.delete_requested.emit)
        self.reset_button.clicked.connect(self.reset_requested.emit)
        row.addWidget(self.delete_button)
        row.addWidget(self.reset_button)
        layout.addLayout(row)
        self.status = QLabel("No physical workpieces. Upload a CAD design, then add one here.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        outer.addWidget(group)

        self.snap_ground_truth = QCheckBox("Snap instance to workpiece (ground truth)")
        self.snap_ground_truth.setChecked(False)
        self.snap_ground_truth.setToolTip("Debug only: after sync Accept, copy the nearest same-design workpiece pose.")
        self.snap_ground_truth.toggled.connect(self.snap_changed.emit)
        outer.addWidget(self.snap_ground_truth)

    @staticmethod
    def _number(low, high, step, suffix):
        control = QDoubleSpinBox()
        control.setRange(float(low), float(high))
        control.setSingleStep(float(step))
        control.setDecimals(1)
        control.setSuffix(suffix)
        return control

    def _design_changed(self, index):
        item = self.design_combo.itemData(index) if index >= 0 else None
        self.design_changed.emit(str(item or ""))

    def selected_design_hash(self):
        value = self.design_combo.currentData()
        return str(value) if value else None

    def set_designs(self, designs, selected_hash=None):
        self.design_combo.blockSignals(True)
        self.design_combo.clear()
        for design_hash, name in designs:
            self.design_combo.addItem(name, design_hash)
        if selected_hash is not None:
            row = self.design_combo.findData(selected_hash)
            if row >= 0:
                self.design_combo.setCurrentIndex(row)
        self.design_combo.blockSignals(False)
        has_design = self.design_combo.count() > 0
        self.add_button.setEnabled(has_design)
        self.random_button.setEnabled(has_design)

    def set_workpieces(self, workpieces, design_names, selected_id=None):
        self.workpiece_list.blockSignals(True)
        self.workpiece_list.clear()
        for workpiece in workpieces:
            name = design_names.get(workpiece.design_hash, workpiece.design_hash[:10])
            linked = " · matched instance" if any(
                getattr(instance, "workpiece_id", None) == workpiece.id for instance in self._instances
            ) else " · no instance"
            item = QListWidgetItem(f"{workpiece.id} · {name}{linked}")
            if linked.endswith("no instance"):
                item.setForeground(QColor("#737b80"))
            item.setData(Qt.ItemDataRole.UserRole, workpiece.id)
            self.workpiece_list.addItem(item)
        selected_row = next((index for index, item in enumerate(workpieces)
                             if item.id == selected_id), -1)
        self.workpiece_list.setCurrentRow(selected_row)
        self.workpiece_list.blockSignals(False)
        self.delete_button.setEnabled(bool(workpieces))
        self.status.setText(
            f"{len(workpieces)} physical workpiece(s) on the table · "
            f"{sum(1 for item in workpieces if not any(getattr(i, 'workpiece_id', None) == item.id for i in self._instances))} without a matched instance."
        )

    def set_instances(self, instances):
        self._instances = list(instances)

    def values(self):
        return (self.selected_design_hash(), self.x_mm.value() / 1000,
                self.y_mm.value() / 1000, self.yaw_deg.value(),
                int(self.copy_count.value()), self.stable_rest.isChecked())

    def selected_workpiece_id(self):
        item = self.workpiece_list.currentItem()
        return str(item.data(Qt.ItemDataRole.UserRole)) if item else None

    def _workpiece_row_changed(self, row):
        item = self.workpiece_list.item(row) if row >= 0 else None
        self.workpiece_selected.emit(str(item.data(Qt.ItemDataRole.UserRole)) if item else "")
