"""CAD surface drawing and seam editing controls."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QListWidget, QListWidgetItem, QPushButton, QCheckBox, QWidget,
    QVBoxLayout,
)


class DrawingPanel(QWidget):
    draw_started = Signal(str)
    draw_finished = Signal()
    draw_cancelled = Signal()
    set_plane_requested = Signal()
    numeric_point_requested = Signal(object)
    undo_requested = Signal()
    redo_requested = Signal()
    edit_requested = Signal(str, object)
    delete_requested = Signal(str)
    path_selected = Signal(str)
    grid_changed = Signal(bool)
    settings_changed = Signal(object)
    layer_visibility_changed = Signal(str, bool)

    TOOLS = (("Line", "line"), ("Polyline", "polyline"), ("Arc · 3 picks", "arc"),
             ("Circle · center + radius", "circle"), ("Rectangle", "rectangle"),
             ("Spline", "spline"), ("Edge trace", "edge_trace"))
    EDITS = ("move", "rotate", "copy", "mirror", "offset", "trim", "extend", "fillet", "set_layer")

    def __init__(self, cfg: dict, parent=None):
        super().__init__(parent)
        self.cfg = cfg
        self._layer_state = {}
        drawing = cfg.get("drawing", {})
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        group = QGroupBox("Draw and edit seams")
        layout = QVBoxLayout(group)

        self.tool = QComboBox()
        for label, value in self.TOOLS:
            self.tool.addItem(label, value)
        self.snap = QComboBox()
        for label in ("endpoint", "midpoint", "center", "quadrant", "intersection",
                      "perpendicular", "nearest", "corner", "edge", "none"):
            self.snap.addItem(label.title(), label)
        self.snap.setCurrentIndex(self.snap.findData("nearest"))
        self.spacing_mm = self._spin(0.1, 100.0, float(drawing.get("point_spacing_m", .01))*1000, " mm")
        self.snap_mm = self._spin(0.0, 50.0, float(drawing.get("snap_tolerance_m", .008))*1000, " mm")
        self.grid_mm = self._spin(.1, 100.0, float(drawing.get("grid_spacing_m", .01))*1000, " mm")
        form = QFormLayout()
        form.addRow("Tool", self.tool)
        form.addRow("Snap", self.snap)
        form.addRow("Point spacing", self.spacing_mm)
        form.addRow("Snap tolerance", self.snap_mm)
        form.addRow("Grid spacing", self.grid_mm)
        layout.addLayout(form)
        for control in (self.snap,):
            control.currentIndexChanged.connect(self._emit_settings)
        for control in (self.spacing_mm, self.snap_mm, self.grid_mm):
            control.valueChanged.connect(self._emit_settings)

        options = QHBoxLayout()
        self.ortho = QCheckBox("Ortho")
        self.ortho.setChecked(bool(drawing.get("ortho_enabled", False)))
        self.polar = QCheckBox("Polar")
        self.polar.setChecked(bool(drawing.get("polar_enabled", False)))
        self.show_grid = QCheckBox("Grid")
        self.show_grid.toggled.connect(self.grid_changed.emit)
        for control in (self.ortho, self.polar, self.show_grid):
            options.addWidget(control)
            control.toggled.connect(self._emit_settings)
        layout.addLayout(options)

        self.layer_name = QLineEdit(str(drawing.get("seam_layer_default", "weld")))
        self.layer_name.setPlaceholderText("Path layer")
        self.layer_name.setToolTip("New paths use this label; Apply edit → Set layer moves the selected path here.")
        self.layer_name.textChanged.connect(self._emit_settings)
        layout.addWidget(self.layer_name)
        draw_buttons = QHBoxLayout()
        self.start_button = QPushButton("Start · pick surface")
        self.finish_button = QPushButton("Finish")
        self.cancel_button = QPushButton("Cancel")
        self.start_button.clicked.connect(lambda: self.draw_started.emit(str(self.tool.currentData())))
        self.finish_button.clicked.connect(self.draw_finished.emit)
        self.cancel_button.clicked.connect(self.draw_cancelled.emit)
        for button in (self.start_button, self.finish_button, self.cancel_button):
            draw_buttons.addWidget(button)
        layout.addLayout(draw_buttons)
        self.status = QLabel("Select an instance, then draw on its CAD surface.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        numeric = QHBoxLayout()
        self.numeric = [self._spin(-2000, 2000, 0.0, " mm") for _ in range(3)]
        for axis, spin in zip("XYZ", self.numeric):
            numeric.addWidget(QLabel(axis))
            numeric.addWidget(spin)
        numeric_button = QPushButton("Add numeric point")
        numeric_button.clicked.connect(lambda: self.numeric_point_requested.emit(
            tuple(spin.value()/1000.0 for spin in self.numeric)))
        layout.addLayout(numeric)
        layout.addWidget(numeric_button)
        self.plane_button = QPushButton("Set sketch plane from next surface click")
        self.plane_button.clicked.connect(self.set_plane_requested.emit)
        layout.addWidget(self.plane_button)

        self.path_list = QListWidget()
        self.path_list.setMaximumHeight(90)
        self.path_list.currentRowChanged.connect(self._path_row_changed)
        layout.addWidget(self.path_list)
        self.layer_checks = QWidget()
        self.layer_checks_layout = QHBoxLayout(self.layer_checks)
        self.layer_checks_layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.layer_checks)
        edit_row = QHBoxLayout()
        self.edit = QComboBox()
        for value in self.EDITS:
            self.edit.addItem(value.title(), value)
        self.mirror_plane = QComboBox()
        for plane in ("yz", "xz", "xy"):
            self.mirror_plane.addItem(f"Mirror {plane.upper()}", plane)
        self.edit_a = self._spin(-1000, 1000, float(drawing.get("modification_default_distance_m", .01))*1000, " mm")
        self.edit_b = self._spin(-1000, 1000, 0.0, " mm")
        self.edit_c = self._spin(-1000, 1000,
            float(drawing.get("modification_default_distance_m", .01))*1000, " mm")
        self.edit.currentIndexChanged.connect(self._update_edit_units)
        edit_row.addWidget(self.edit)
        edit_row.addWidget(self.edit_a)
        edit_row.addWidget(self.edit_b)
        edit_row.addWidget(self.edit_c)
        layout.addLayout(edit_row)
        layout.addWidget(self.mirror_plane)
        edit_buttons = QHBoxLayout()
        self.apply_button = QPushButton("Apply edit")
        self.delete_button = QPushButton("Delete path")
        self.undo_button = QPushButton("Undo")
        self.redo_button = QPushButton("Redo")
        self.apply_button.clicked.connect(self._apply_edit)
        self.delete_button.clicked.connect(self._delete_path)
        self.undo_button.clicked.connect(self.undo_requested.emit)
        self.redo_button.clicked.connect(self.redo_requested.emit)
        for button in (self.apply_button, self.delete_button, self.undo_button, self.redo_button):
            edit_buttons.addWidget(button)
        layout.addLayout(edit_buttons)
        outer.addWidget(group)
        self.set_active(False)

    @staticmethod
    def _spin(low, high, value, suffix):
        spin = QDoubleSpinBox()
        spin.setRange(float(low), float(high))
        spin.setDecimals(1)
        spin.setSingleStep(1.0)
        spin.setValue(float(value))
        spin.setSuffix(suffix)
        return spin

    def settings(self):
        return {"snap": str(self.snap.currentData()),
                "spacing_m": self.spacing_mm.value()/1000.0,
                "snap_tolerance_m": self.snap_mm.value()/1000.0,
                "grid_spacing_m": self.grid_mm.value()/1000.0,
                "ortho": self.ortho.isChecked(), "polar": self.polar.isChecked(),
                "layer": self.layer_name.text().strip() or "weld"}

    def _emit_settings(self, *_):
        self.settings_changed.emit(self.settings())

    def set_active(self, active: bool):
        self.finish_button.setEnabled(active)
        self.cancel_button.setEnabled(active)

    def set_status(self, text: str):
        self.status.setText(str(text))

    def set_paths(self, paths, selected_id=None):
        self.path_list.blockSignals(True)
        self.path_list.clear()
        selected_row = -1
        for row, path in enumerate(paths):
            item = QListWidgetItem(f"{path.name}  ·  {path.layer}  ·  {len(path.waypoints)} pts")
            item.setData(Qt.ItemDataRole.UserRole, path.id)
            self.path_list.addItem(item)
            if path.id == selected_id:
                selected_row = row
        self.path_list.setCurrentRow(selected_row)
        self.path_list.blockSignals(False)
        while self.layer_checks_layout.count():
            item = self.layer_checks_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        layers = sorted({path.layer for path in paths})
        for layer in layers:
            check = QCheckBox(layer)
            check.setChecked(self._layer_state.get(layer, True))
            check.toggled.connect(lambda value, name=layer:
                                  self._set_layer_visibility(name, value))
            self.layer_checks_layout.addWidget(check)

    def _set_layer_visibility(self, layer, visible):
        self._layer_state[str(layer)] = bool(visible)
        self.layer_visibility_changed.emit(str(layer), bool(visible))

    def selected_path_id(self):
        item = self.path_list.currentItem()
        return str(item.data(Qt.ItemDataRole.UserRole)) if item else None

    def _path_row_changed(self, row):
        item = self.path_list.item(row) if row >= 0 else None
        self.path_selected.emit(str(item.data(Qt.ItemDataRole.UserRole)) if item else "")

    def _delete_path(self):
        path_id = self.selected_path_id()
        if path_id:
            self.delete_requested.emit(path_id)

    def _apply_edit(self):
        values = {"a": self.edit_a.value(), "b": self.edit_b.value(),
                  "c": self.edit_c.value(),
                  "mirror_plane": str(self.mirror_plane.currentData())}
        self.edit_requested.emit(str(self.edit.currentData()), values)

    def _update_edit_units(self, *_):
        angle = str(self.edit.currentData()) == "rotate"
        suffix = "°" if angle else " mm"
        for spin in (self.edit_a, self.edit_b, self.edit_c):
            spin.setSuffix(suffix)

