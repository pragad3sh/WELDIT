"""Compact capture controls and RGB/depth previews for the side panel."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout,
                               QLabel, QPushButton, QVBoxLayout, QWidget)


class ScanPanel(QGroupBox):
    capture_requested = Signal()
    tcp_position_changed = Signal(object)
    tcp_save_requested = Signal(object)

    def __init__(self, cfg: dict, parent=None):
        super().__init__("Virtual RGB-D scan", parent)
        self.cfg = cfg
        self._saved_tcp_m = tuple(float(value) for value in cfg["torch"]["wire_tip_local_m"])
        layout = QVBoxLayout(self)
        self.capture_button = QPushButton("Capture RGB-D scan")
        self.capture_button.clicked.connect(self.capture_requested.emit)
        layout.addWidget(self.capture_button)
        self.status = QLabel("No scan captured")
        layout.addWidget(self.status)
        previews = QHBoxLayout()
        self.rgb = QLabel("RGB")
        self.depth = QLabel("Depth")
        for label in (self.rgb, self.depth):
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setFixedSize(134, 104)
            label.setStyleSheet("background:#15222b;color:#d8e0e6")
            previews.addWidget(label)
        layout.addLayout(previews)
        tcp_group = QGroupBox("Live TCP position · torch frame", self)
        tcp_layout = QVBoxLayout(tcp_group)
        form = QFormLayout()
        self.tcp_controls = {}
        limit_mm = float(cfg["ui"].get("tcp_adjustment_limit_mm", 500.0))
        step_mm = float(cfg["ui"].get("tcp_adjustment_step_mm", 0.1))
        for axis, value_m in zip(("x", "y", "z"), self._saved_tcp_m):
            control = QDoubleSpinBox(tcp_group)
            control.setRange(-limit_mm, limit_mm)
            control.setDecimals(3)
            control.setSingleStep(step_mm)
            control.setSuffix(" mm")
            control.setValue(value_m * 1000.0)
            control.valueChanged.connect(self._emit_tcp_position)
            self.tcp_controls[axis] = control
            form.addRow(axis.upper(), control)
        tcp_layout.addLayout(form)
        tcp_buttons = QHBoxLayout()
        self.tcp_reset_button = QPushButton("Reset", tcp_group)
        self.tcp_save_button = QPushButton("Save as default", tcp_group)
        self.tcp_reset_button.clicked.connect(self.reset_tcp_position)
        self.tcp_save_button.clicked.connect(
            lambda: self.tcp_save_requested.emit(self.tcp_position_local_m()))
        tcp_buttons.addWidget(self.tcp_reset_button)
        tcp_buttons.addWidget(self.tcp_save_button)
        tcp_layout.addLayout(tcp_buttons)
        self.tcp_status = QLabel("Changes move the marker live; re-plan before welding.", tcp_group)
        self.tcp_status.setWordWrap(True)
        tcp_layout.addWidget(self.tcp_status)
        layout.addWidget(tcp_group)

    def tcp_position_local_m(self):
        return tuple(self.tcp_controls[axis].value() / 1000.0 for axis in ("x", "y", "z"))

    def _emit_tcp_position(self, *_):
        self.tcp_position_changed.emit(self.tcp_position_local_m())

    def reset_tcp_position(self):
        for axis, value_m in zip(("x", "y", "z"), self._saved_tcp_m):
            self.tcp_controls[axis].setValue(value_m * 1000.0)

    def set_tcp_position(self, position_local_m):
        for axis, value_m in zip(("x", "y", "z"), position_local_m):
            control = self.tcp_controls[axis]
            control.blockSignals(True)
            control.setValue(float(value_m) * 1000.0)
            control.blockSignals(False)

    def set_tcp_saved(self, position_local_m):
        self._saved_tcp_m = tuple(float(value) for value in position_local_m)
        self.tcp_status.setText("TCP position saved as the startup default.")

    @staticmethod
    def _pixmap(array: np.ndarray, grayscale: bool) -> QPixmap:
        values = np.ascontiguousarray(array, dtype=np.uint8)
        height, width = values.shape[:2]
        if grayscale:
            image = QImage(values.data, width, height, width,
                           QImage.Format.Format_Grayscale8).copy()
        else:
            image = QImage(values.data, width, height, width * 3,
                           QImage.Format.Format_RGB888).copy()
        return QPixmap.fromImage(image)

    def set_scan(self, rgb: np.ndarray, depth_gray: np.ndarray,
                 point_count: int, depth_near_m: float, depth_far_m: float):
        self.status.setText(f"{point_count:,} points · depth {depth_near_m:.3f}–{depth_far_m:.3f} m")
        self.rgb.setPixmap(self._pixmap(rgb, False).scaled(
            self.rgb.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation))
        self.depth.setPixmap(self._pixmap(depth_gray, True).scaled(
            self.depth.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation))
