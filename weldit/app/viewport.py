"""Unified PyVista view of the MuJoCo workcell and pure-Python scene."""
from __future__ import annotations

from pathlib import Path
import time

import mujoco
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget
from scipy.spatial.transform import Rotation
import trimesh
import vtk

from .demo_scene import ROOT
from .picking import InstanceActorRegistry
from weldit.core.path import SeamPath


def _faces_to_pyvista(faces: np.ndarray) -> np.ndarray:
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    return np.column_stack((np.full(len(faces), 3, dtype=np.int64), faces)).ravel()


def _matrix4(T: np.ndarray) -> vtk.vtkMatrix4x4:
    matrix = vtk.vtkMatrix4x4()
    values = np.asarray(T, dtype=float).reshape(4, 4)
    for row in range(4):
        for column in range(4):
            matrix.SetElement(row, column, float(values[row, column]))
    return matrix


def _world_pose(position, rotation) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = np.asarray(rotation, dtype=float).reshape(3, 3)
    T[:3, 3] = np.asarray(position, dtype=float)
    return T


def mujoco_geom_polydata(model, geom_id: int) -> pv.PolyData:
    """Build one immutable VTK mesh for a compiled MuJoCo geom."""
    geom_type = int(model.geom_type[geom_id])
    if geom_type == int(mujoco.mjtGeom.mjGEOM_MESH):
        mesh_id = int(model.geom_dataid[geom_id])
        first_vertex = int(model.mesh_vertadr[mesh_id])
        vertex_count = int(model.mesh_vertnum[mesh_id])
        first_face = int(model.mesh_faceadr[mesh_id])
        face_count = int(model.mesh_facenum[mesh_id])
        vertices = np.asarray(model.mesh_vert[first_vertex:first_vertex + vertex_count], float)
        faces = np.asarray(model.mesh_face[first_face:first_face + face_count], np.int64)
        return pv.PolyData(vertices, _faces_to_pyvista(faces))
    size = np.asarray(model.geom_size[geom_id], float)
    if geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        return pv.Sphere(radius=float(size[0]), theta_resolution=12, phi_resolution=10)
    if geom_type in (int(mujoco.mjtGeom.mjGEOM_CYLINDER),
                     int(mujoco.mjtGeom.mjGEOM_CAPSULE)):
        poly = pv.Cylinder(center=(0, 0, 0), direction=(0, 0, 1),
                           radius=float(size[0]), height=float(2 * size[1]),
                           resolution=16)
        if geom_type == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            for z in (-float(size[1]), float(size[1])):
                poly = poly.merge(pv.Sphere(radius=float(size[0]), center=(0, 0, z),
                                            theta_resolution=10, phi_resolution=8))
        return poly
    if geom_type == int(mujoco.mjtGeom.mjGEOM_BOX):
        return pv.Cube(x_length=float(size[0] * 2), y_length=float(size[1] * 2),
                       z_length=float(size[2] * 2))
    if geom_type == int(mujoco.mjtGeom.mjGEOM_PLANE):
        return pv.Plane(center=(0, 0, 0), direction=(0, 0, 1),
                        i_size=20, j_size=20, i_resolution=1, j_resolution=1)
    raise ValueError(f"Unsupported MuJoCo geom type {geom_type}")


class SceneViewport(QWidget):
    hover_changed = Signal(object, float)
    workpiece_hovered = Signal(object, float)
    instance_clicked = Signal(object)
    workpiece_clicked = Signal(object)
    surface_picked = Signal(object, object)
    gizmo_rotation_changed = Signal(object)

    def __init__(self, model, scene, cfg: dict, parent=None):
        super().__init__(parent)
        self.cfg = cfg
        self.model = model
        self.data = mujoco.MjData(model)
        self.mesh_cache: dict[str, pv.PolyData] = {}
        self.robot_actors: list[tuple[int, object]] = []
        self.world_actors: list[object] = []
        self.workpiece_actors: dict[str, object] = {}
        self.instance_actors: dict[str, object] = {}
        self.instance_registry = InstanceActorRegistry()
        self.workpiece_registry = InstanceActorRegistry()
        self.path_actors: list[object] = []
        self.plan_actors: list[object] = []
        self.unknown_actors: list[object] = []
        self.point_cloud_actor = None
        self.camera_actor = None
        self.preview_actor = None
        self.preview_design_hash = None
        self.preview_mesh = None
        self.preview_path_actors: list[object] = []
        self.sketch_grid_actor = None
        self._surface_pick_mode: str | None = None
        self.path_layer_visibility: dict[str, bool] = {}
        self.ghost_actors: list[object] = []
        self.last_hover_latency_ms = 0.0
        self._last_hover_id = None
        self._last_click_pos = None
        self.view_mode = "workcell"
        self.robot_frame_axes = None
        self.part_frame_axes = None
        self._rotation_gizmo = None
        self._gizmo_dragging = False
        self._gizmo_anchor_rotation = np.eye(3)
        self._gizmo_anchor_offset = np.eye(3)
        self._layer_visible = {"robot": True, "cloud": False,
                               "camera": True, "seams": True}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.plotter = QtInteractor(self, auto_update=False)
        layout.addWidget(self.plotter.interactor)
        self.plotter.set_background("#e6edf2", top="#b8c7d1")
        self.plotter.enable_lightkit()
        self._add_view_axes()
        self.plotter.enable_anti_aliasing("ssaa")
        self._build_model_actors()
        self.set_scene(scene)
        self._add_camera_frustum()
        self._add_alignment_axes()
        self._install_pickers()
        self.view_preset("iso")

    def set_rotation_gizmo(self, position_world, rotation_world, offset_world):
        """Show a draggable VTK rotation handle at the TCP and report its offset."""
        if self._gizmo_dragging:
            return
        if self._rotation_gizmo is None:
            self._rotation_gizmo = vtk.vtkBoxWidget2()
            self._rotation_gizmo.SetInteractor(self.plotter.iren.interactor)
            self._rotation_gizmo.SetCurrentRenderer(self.plotter.renderer)
            rep = vtk.vtkBoxRepresentation()
            rep.SetPlaceFactor(1.0)
            rep.SetHandleSize(float(self.cfg["ui"].get("tcp_gizmo_handle_size", 0.012)))
            rep.SetForegroundColor(0.90, 0.30, 0.08)
            rep.SetInteractionColor(1.0, 0.72, 0.12)
            self._rotation_gizmo.SetRepresentation(rep)
            self._rotation_gizmo.AddObserver(vtk.vtkCommand.InteractionEvent,
                                             self._on_rotation_gizmo)
            self._rotation_gizmo.AddObserver(vtk.vtkCommand.StartInteractionEvent,
                                             self._on_rotation_start)
            self._rotation_gizmo.AddObserver(vtk.vtkCommand.EndInteractionEvent,
                                             self._on_rotation_end)
        position = np.asarray(position_world, float).reshape(3)
        half = float(self.cfg["ui"].get("tcp_gizmo_size", 0.12)) / 2
        bounds = [position[0]-half, position[0]+half,
                  position[1]-half, position[1]+half,
                  position[2]-half, position[2]+half]
        rep = self._rotation_gizmo.GetRepresentation()
        rep.PlaceWidget(bounds)
        self._gizmo_anchor_rotation = np.asarray(rotation_world, float).reshape(3, 3).copy()
        self._gizmo_anchor_offset = np.asarray(offset_world, float).reshape(3, 3).copy()
        self._gizmo_anchor_position = position.copy()
        self._gizmo_pending_offset = self._gizmo_anchor_offset.copy()
        self._rotation_gizmo.SetEnabled(1)
        self.plotter.render()

    def _on_rotation_start(self, _widget, _event):
        self._gizmo_dragging = True

    def _on_rotation_end(self, _widget, _event):
        self._gizmo_dragging = False
        self._gizmo_anchor_offset = self._gizmo_pending_offset.copy()
        position = self._gizmo_anchor_position
        half = float(self.cfg["ui"].get("tcp_gizmo_size", 0.12)) / 2
        self._rotation_gizmo.GetRepresentation().PlaceWidget([
            position[0]-half, position[0]+half, position[1]-half,
            position[1]+half, position[2]-half, position[2]+half])
        self.plotter.render()

    def hide_rotation_gizmo(self):
        if self._rotation_gizmo is not None:
            self._rotation_gizmo.SetEnabled(0)

    def _on_rotation_gizmo(self, widget, _event):
        transform = vtk.vtkTransform()
        widget.GetRepresentation().GetTransform(transform)
        delta = np.asarray([[transform.GetMatrix().GetElement(r, c) for c in range(3)]
                            for r in range(3)])
        # Box scaling handles are not orientation input; keep only a proper rotation.
        u, _, vt = np.linalg.svd(delta)
        delta = u @ vt
        if np.linalg.det(delta) < 0:
            u[:, -1] *= -1
            delta = u @ vt
        if np.allclose(delta, np.eye(3), atol=1e-6):
            return
        new_offset = delta @ self._gizmo_anchor_offset
        self._gizmo_pending_offset = new_offset
        self.gizmo_rotation_changed.emit(new_offset)

    def _actor_for_geom(self, geom_id: int):
        try:
            poly = mujoco_geom_polydata(self.model, geom_id)
        except ValueError:
            return None
        material_id = int(self.model.geom_matid[geom_id])
        rgba = (np.asarray(self.model.mat_rgba[material_id], dtype=float)
                if material_id >= 0 else np.asarray(self.model.geom_rgba[geom_id], dtype=float))
        geom_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        colors = self.cfg["ui"].get("viewport_scene_colors", {})
        color_key = ("table_leg" if geom_name.startswith("table_leg_") else geom_name)
        if color_key in colors:
            rgba = np.r_[np.asarray(colors[color_key], float), rgba[3]]
        lighting = self.cfg["ui"].get("viewport_lighting", {})
        actor = self.plotter.add_mesh(
            poly, color=tuple(np.clip(rgba[:3], 0, 1)), opacity=float(rgba[3]),
            smooth_shading=poly.n_cells > 100, show_edges=False,
            ambient=float(lighting.get("ambient", 0.38)),
            diffuse=float(lighting.get("diffuse", 0.62)),
            specular=float(lighting.get("specular", 0.16)),
            pickable=False, name=f"mujoco-geom-{geom_id}")
        return actor

    def _build_model_actors(self):
        mujoco.mj_forward(self.model, self.data)
        for geom_id in range(self.model.ngeom):
            group = int(self.model.geom_group[geom_id])
            if group in (2, 3):
                continue
            actor = self._actor_for_geom(geom_id)
            if actor is None:
                continue
            transform = _world_pose(self.data.geom_xpos[geom_id], self.data.geom_xmat[geom_id])
            actor.SetUserMatrix(_matrix4(transform))
            if group == 1:
                self.robot_actors.append((geom_id, actor))
            else:
                self.world_actors.append(actor)

    def _part_polydata(self, design_hash: str, mesh_path: str) -> pv.PolyData:
        if design_hash not in self.mesh_cache:
            mesh = trimesh.load(ROOT / Path(mesh_path), force="mesh", process=False)
            self.mesh_cache[design_hash] = pv.PolyData(
                np.asarray(mesh.vertices, float), _faces_to_pyvista(mesh.faces))
        return self.mesh_cache[design_hash]

    def set_scene(self, scene):
        for actor in list(self.workpiece_actors.values()):
            self.plotter.remove_actor(actor, render=False)
        self.workpiece_actors.clear()
        for actor in list(self.instance_actors.values()):
            self.plotter.remove_actor(actor, render=False)
        self.instance_actors.clear()
        self.instance_registry = InstanceActorRegistry()
        self.workpiece_registry = InstanceActorRegistry()
        workpiece_color = self.cfg["ui"].get("workpiece_color_rgb", [0.58, 0.61, 0.64])
        for workpiece in scene.workpieces.values():
            design = scene.designs[workpiece.design_hash]
            poly = self._part_polydata(workpiece.design_hash, design.mesh_path)
            actor = self.plotter.add_mesh(poly, color=tuple(workpiece_color),
                opacity=float(self.cfg["ui"].get("workpiece_opacity", 0.72)),
                show_edges=False, smooth_shading=True, pickable=True,
                name=f"workpiece-{workpiece.id}")
            actor.SetUserMatrix(_matrix4(np.asarray(workpiece.T_world_part, float)))
            self.workpiece_actors[workpiece.id] = actor
            self.workpiece_registry.register(actor, workpiece.id)
        for instance in scene.instances.values():
            design = scene.designs[instance.design_hash]
            poly = self._part_polydata(instance.design_hash, design.mesh_path)
            actor = self.plotter.add_mesh(poly, color="#53778d", show_edges=False,
                                          smooth_shading=True, pickable=True,
                                          name=f"instance-{instance.id}")
            actor.SetUserMatrix(_matrix4(np.asarray(instance.T_world_part, float)))
            self.instance_actors[instance.id] = actor
            self.instance_registry.register(actor, instance.id)
        self.update_selection(scene.hovered_id, scene.selected_id)
        self.plotter.render()

    def rebuild(self, model, scene):
        self.model = model
        self.data = mujoco.MjData(model)
        self.plotter.clear()
        self.mesh_cache.clear()
        self.robot_actors.clear()
        self.world_actors.clear()
        self.workpiece_actors.clear()
        self.instance_actors.clear()
        self.instance_registry = InstanceActorRegistry()
        self.workpiece_registry = InstanceActorRegistry()
        self.path_actors.clear()
        self.plan_actors.clear()
        self.sketch_grid_actor = None
        self.unknown_actors.clear()
        self.point_cloud_actor = None
        self.camera_actor = None
        self.preview_actor = None
        self.preview_path_actors.clear()
        self.ghost_actors.clear()
        self.plotter.set_background("#e6edf2", top="#b8c7d1")
        self.plotter.enable_lightkit()
        self._build_model_actors()
        self.set_scene(scene)
        self._add_camera_frustum()
        self._add_alignment_axes()
        self._add_view_axes()
        self.view_mode = "workcell"
        self.view_preset("iso")

    def _add_alignment_axes(self):
        """Show robot base and aligned part frames without XYZ text labels."""
        base = np.asarray(self.cfg["robot"]["base_pose_world"], float)
        T_world_base = np.eye(4)
        T_world_base[:3, 3] = base
        self.robot_frame_axes = vtk.vtkAxesActor()
        length = float(self.cfg["ui"].get("sync_robot_frame_axis_length_m", 0.12))
        self.robot_frame_axes.SetTotalLength(length, length, length)
        self.robot_frame_axes.SetAxisLabels(False)
        self.robot_frame_axes.SetShaftTypeToCylinder()
        self.robot_frame_axes.SetUserMatrix(_matrix4(T_world_base))
        self.robot_frame_axes.SetVisibility(False)
        self.plotter.add_actor(self.robot_frame_axes, reset_camera=False, render=False)
        self.part_frame_axes = vtk.vtkAxesActor()
        length = float(self.cfg["ui"].get("sync_part_frame_axis_length_m", 0.08))
        self.part_frame_axes.SetTotalLength(length, length, length)
        self.part_frame_axes.SetAxisLabels(False)
        self.part_frame_axes.SetShaftTypeToCylinder()
        self.part_frame_axes.SetVisibility(False)
        self.plotter.add_actor(self.part_frame_axes, reset_camera=False, render=False)

    def _add_view_axes(self):
        self.orientation_axes_actor = self.plotter.add_axes(color="#26343f", line_width=1)
        self.orientation_axes_actor.SetAxisLabels(False)

    def set_view_mode(self, mode: str):
        """Show the workcell or the point-cloud/CAD alignment view."""
        mode = str(mode)
        if mode not in {"workcell", "sync"}:
            raise ValueError(f"unknown viewport mode {mode}")
        self.view_mode = mode
        sync = mode == "sync"
        for actor in self.world_actors:
            actor.SetVisibility(not sync)
        for _, actor in self.robot_actors:
            actor.SetVisibility(not sync and self._layer_visible["robot"])
        for actor in (*self.workpiece_actors.values(), *self.instance_actors.values()):
            actor.SetVisibility(not sync)
        for actor in self.path_actors + self.plan_actors + self.ghost_actors:
            actor.SetVisibility(not sync and self._layer_visible["seams"])
        for actor in self.preview_path_actors:
            actor.SetVisibility(sync)
        if self.camera_actor is not None:
            self.camera_actor.SetVisibility(not sync and self._layer_visible["camera"])
        if self.point_cloud_actor is not None:
            self.point_cloud_actor.SetVisibility(sync or self._layer_visible["cloud"])
        for actor in self.unknown_actors:
            actor.SetVisibility(sync or self._layer_visible["cloud"])
        if self.preview_actor is not None:
            self.preview_actor.SetVisibility(sync)
        if self.robot_frame_axes is not None:
            self.robot_frame_axes.SetVisibility(sync)
        if self.part_frame_axes is not None:
            self.part_frame_axes.SetVisibility(sync and self.preview_actor is not None)
        if sync:
            self.plotter.reset_camera()
            self.plotter.view_isometric()
        else:
            self.view_preset("iso")
        self.plotter.render()

    def _install_pickers(self):
        self._prop_picker = vtk.vtkCellPicker()
        self._prop_picker.SetTolerance(float(self.cfg["ui"].get("picker_tolerance", 0.0005)))
        interactor = self.plotter.iren
        interactor.add_observer("LeftButtonPressEvent", self._on_mouse_press)
        interactor.add_observer("LeftButtonReleaseEvent", self._on_mouse_release)

    def _pick_at(self, x: int, y: int):
        renderer = self.plotter.renderer
        if self._prop_picker.Pick(int(x), int(y), 0, renderer):
            actor = self._prop_picker.GetActor()
            instance_id = self.instance_registry.resolve(actor)
            if instance_id is not None:
                return "instance", instance_id
            workpiece_id = self.workpiece_registry.resolve(actor)
            if workpiece_id is not None:
                return "workpiece", workpiece_id
        return None

    def _on_mouse_move(self, caller, event):
        started = time.perf_counter()
        x, y = caller.GetEventPosition()
        target = self._pick_at(x, y)
        self.last_hover_latency_ms = (time.perf_counter() - started) * 1000
        if target != self._last_hover_id:
            self._last_hover_id = target
            self.hover_changed.emit(target[1] if target and target[0] == "instance" else None,
                                    self.last_hover_latency_ms)
            self.workpiece_hovered.emit(target[1] if target and target[0] == "workpiece" else None,
                                        self.last_hover_latency_ms)

    def _on_mouse_press(self, caller, event):
        if self._surface_pick_mode is None:
            self._last_click_pos = None
            return
        self._last_click_pos = tuple(self.plotter.iren.get_event_position())

    def _on_mouse_release(self, caller, event):
        if self._last_click_pos is None:
            return
        start = np.asarray(self._last_click_pos, float)
        end = np.asarray(self.plotter.iren.get_event_position(), float)
        self._last_click_pos = None
        if np.linalg.norm(end - start) <= float(self.cfg["ui"].get("click_drag_threshold_px", 5)):
            target = self._pick_at(int(end[0]), int(end[1]))
            if self._surface_pick_mode is not None:
                if target and target[0] == "instance":
                    point_world = np.asarray(self._prop_picker.GetPickPosition(), float)
                    mode = self._surface_pick_mode
                    self._surface_pick_mode = None
                    payload = {"instance_id": target[1], "point_world": point_world,
                               "face_id": int(self._prop_picker.GetCellId())}
                    self.surface_picked.emit(mode, payload)
                return
            if target and target[0] == "workpiece":
                self.workpiece_clicked.emit(target[1])
            else:
                self.instance_clicked.emit(target[1] if target else None)

    def update_selection(self, hovered_id: str | None, selected_id: str | None):
        ui_cfg = self.cfg["ui"]
        for instance_id, actor in self.instance_actors.items():
            prop = actor.GetProperty()
            if instance_id == selected_id:
                prop.SetColor(*ui_cfg.get("selected_color_rgb", [1.0, 0.62, 0.12]))
                prop.SetOpacity(1.0)
                prop.SetEdgeVisibility(True)
                prop.SetEdgeColor(0.2, 0.12, 0.02)
                prop.SetLineWidth(2.0)
            elif instance_id == hovered_id:
                prop.SetColor(*ui_cfg.get("hover_color_rgb", [0.1, 0.78, 0.95]))
                prop.SetOpacity(1.0)
                prop.SetEdgeVisibility(True)
                prop.SetEdgeColor(0.0, 0.32, 0.45)
                prop.SetLineWidth(2.0)
            else:
                prop.SetColor(*ui_cfg.get("instance_color_rgb", [0.32, 0.47, 0.56]))
                prop.SetOpacity(float(ui_cfg.get("dimmed_instance_opacity", 0.72))
                                 if selected_id is not None else 1.0)
                prop.SetEdgeVisibility(False)
        self.plotter.render()

    def update_robot_pose(self, qpos):
        self.data.qpos[:len(qpos)] = np.asarray(qpos, float)
        mujoco.mj_forward(self.model, self.data)
        for geom_id, actor in self.robot_actors:
            actor.SetUserMatrix(_matrix4(_world_pose(
                self.data.geom_xpos[geom_id], self.data.geom_xmat[geom_id])))

    def set_layer(self, layer: str, visible: bool):
        self._layer_visible[layer] = bool(visible)
        if layer == "robot":
            for _, actor in self.robot_actors:
                actor.SetVisibility(visible)
        elif layer == "cloud" and self.point_cloud_actor is not None:
            self.point_cloud_actor.SetVisibility(visible)
            for actor in self.unknown_actors:
                actor.SetVisibility(visible)
        elif layer == "camera" and self.camera_actor is not None:
            self.camera_actor.SetVisibility(visible)
        elif layer == "seams":
            for actor in self.path_actors + self.plan_actors:
                actor.SetVisibility(visible)
        self.plotter.render()

    def begin_surface_pick(self, mode: str):
        self._surface_pick_mode = str(mode)

    def cancel_surface_pick(self):
        self._surface_pick_mode = None

    def set_path_layer(self, layer: str, visible: bool):
        self.path_layer_visibility[str(layer)] = bool(visible)
        self.set_layer("seams", self._layer_visible["seams"])

    def set_point_cloud(self, points_world: np.ndarray, unknown_clusters=()):
        if self.point_cloud_actor is not None:
            self.plotter.remove_actor(self.point_cloud_actor, render=False)
        for actor in self.unknown_actors:
            self.plotter.remove_actor(actor, render=False)
        self.unknown_actors.clear()
        points = np.asarray(points_world, float).reshape(-1, 3)
        if len(points):
            self.point_cloud_actor = self.plotter.add_points(
                pv.PolyData(points), color="#4cadd0", point_size=4,
                render_points_as_spheres=True, pickable=False,
                name="camera-point-cloud")
            self.point_cloud_actor.SetVisibility(self._layer_visible["cloud"])
        else:
            self.point_cloud_actor = None
        for index, cluster in enumerate(unknown_clusters):
            cluster = np.asarray(cluster, float).reshape(-1, 3)
            if not len(cluster):
                continue
            actor = self.plotter.add_points(pv.PolyData(cluster), color="#91989d",
                point_size=5, render_points_as_spheres=True, pickable=False,
                name=f"unknown-cluster-{index}")
            actor.SetVisibility(self._layer_visible["cloud"])
            self.unknown_actors.append(actor)
        self.plotter.render()

    def set_path_actors(self, scene, instance_id: str | None, selected_path_id: str | None = None):
        for actor in self.path_actors:
            self.plotter.remove_actor(actor, render=False)
        self.path_actors.clear()
        if instance_id is not None and instance_id in scene.instances:
            for path in scene.instance_seams_in_world(instance_id):
                if not path.enabled:
                    continue
                points = np.asarray([waypoint.p_part for waypoint in path.waypoints], float)
                line = pv.lines_from_points(points)
                layer_colors = self.cfg["ui"].get("seam_layer_colors_rgb", {})
                color = layer_colors.get(path.layer, layer_colors.get(
                    "default", self.cfg["ui"].get("seam_path_color_rgb", [0.98, 0.72, 0.12])))
                actor = self.plotter.add_mesh(line,
                    color=tuple(color),
                    line_width=float(self.cfg["ui"].get("selected_seam_line_width", 7)
                                     if path.id == selected_path_id else
                                     self.cfg["ui"].get("seam_path_line_width", 5)),
                    render_lines_as_tubes=True, pickable=False, name=f"design-seam-{path.id}")
                actor.SetVisibility(self.path_layer_visibility.get(path.layer, True))
                self.path_actors.append(actor)
        self.set_layer("seams", self._layer_visible["seams"])

    def set_sketch_grid(self, T_world_part, origin_part, u_part, v_part,
                        spacing_m: float, half_extent_m: float, visible: bool):
        if self.sketch_grid_actor is not None:
            self.plotter.remove_actor(self.sketch_grid_actor, render=False)
            self.sketch_grid_actor = None
        if not visible:
            self.plotter.render()
            return
        T = np.asarray(T_world_part, float)
        origin = np.asarray(origin_part, float)
        u = np.asarray(u_part, float); v = np.asarray(v_part, float)
        spacing = max(float(spacing_m), .001)
        extent = max(float(half_extent_m), spacing)
        values = np.arange(-extent, extent + spacing*.5, spacing)
        lines = []
        for value in values:
            for start, end in ((origin+value*u-extent*v, origin+value*u+extent*v),
                               (origin+value*v-extent*u, origin+value*v+extent*u)):
                lines.extend((T[:3,:3]@start+T[:3,3], T[:3,:3]@end+T[:3,3]))
        self.sketch_grid_actor = self.plotter.add_lines(
            np.asarray(lines), color=tuple(self.cfg.get("drawing", {}).get(
                "sketch_grid_color_rgb", [0.32, .48, .57])), width=1.0,
            connected=False, name="surface-sketch-grid")
        self.plotter.render()

    def set_plan(self, plans, transition_paths=()):
        for actor in self.plan_actors:
            self.plotter.remove_actor(actor, render=False)
        self.plan_actors.clear()
        data = mujoco.MjData(self.model)
        tcp_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tcp")

        def tcp_points(q_values):
            points = []
            for q in q_values or []:
                data.qpos[:len(q)] = np.asarray(q, float)
                mujoco.mj_forward(self.model, data)
                points.append(data.site_xpos[tcp_site_id].copy())
            return np.asarray(points, float).reshape(-1, 3)

        def add_tcp_segment(points, color, name):
            if len(points) < 2:
                return
            actor = self.plotter.add_mesh(pv.lines_from_points(points), color=tuple(color),
                line_width=float(self.cfg["ui"].get("tcp_path_line_width", 4)),
                render_lines_as_tubes=True, pickable=False, name=name)
            self.plan_actors.append(actor)

        tcp_color = self.cfg["ui"].get("planned_tcp_color_rgb", [0.10, 0.72, 0.92])
        transit_color = self.cfg["ui"].get("approach_path_color_rgb", [0.65, 0.43, 0.78])
        for plan in plans:
            add_tcp_segment(tcp_points(plan.approach_path), transit_color, "tcp-approach")
            weld_q = ([sample["q"] for sample in plan.trajectory]
                      if plan.trajectory else [waypoint.q for waypoint in plan.waypoints])
            add_tcp_segment(tcp_points(weld_q), tcp_color if plan.success else [0.86, 0.20, 0.25],
                            "planned-tcp-weld")
            add_tcp_segment(tcp_points(plan.retract_path), transit_color, "tcp-retract")
        for index, path in enumerate(transition_paths or []):
            add_tcp_segment(tcp_points(path), transit_color, f"tcp-transition-{index}")
        self.set_layer("seams", self._layer_visible["seams"])

    def set_candidate_preview(self, design, T_world_part: np.ndarray):
        poly = self._part_polydata(design.mesh_hash, design.mesh_path)
        if self.preview_actor is None or self.preview_design_hash != design.mesh_hash:
            if self.preview_actor is not None:
                self.plotter.remove_actor(self.preview_actor, render=False)
            self.preview_actor = self.plotter.add_mesh(poly, color="#f29b38", opacity=0.4,
                show_edges=True, edge_color="#6c4017", pickable=False,
                name="sync-candidate-preview")
            self.preview_design_hash = design.mesh_hash
            self.preview_mesh = poly
        self.preview_actor.SetUserMatrix(_matrix4(T_world_part))
        self.preview_actor.SetVisibility(True)
        for actor in self.preview_path_actors:
            self.plotter.remove_actor(actor, render=False)
        self.preview_path_actors.clear()
        for path_value in design.weld_paths:
            path = path_value if isinstance(path_value, SeamPath) else SeamPath.from_dict(path_value)
            if not path.enabled or len(path.waypoints) < 2:
                continue
            local_points = np.asarray([waypoint.p_part for waypoint in path.waypoints], float)
            actor = self.plotter.add_mesh(
                pv.lines_from_points(local_points), color="#f6c453", line_width=5,
                render_lines_as_tubes=True, pickable=False,
                name=f"sync-seam-preview-{path.id}")
            actor.SetUserMatrix(_matrix4(T_world_part))
            actor.SetVisibility(self.view_mode == "sync")
            self.preview_path_actors.append(actor)
        if self.part_frame_axes is not None:
            self.part_frame_axes.SetUserMatrix(_matrix4(T_world_part))
            self.part_frame_axes.SetVisibility(self.view_mode == "sync")
        self.plotter.render()

    def clear_candidate_preview(self):
        if self.preview_actor is not None:
            self.preview_actor.SetVisibility(False)
        for actor in self.preview_path_actors:
            actor.SetVisibility(False)
        if self.part_frame_axes is not None:
            self.part_frame_axes.SetVisibility(False)
            self.plotter.render()

    def _add_camera_frustum(self):
        camera = self.cfg["camera"]
        position = np.asarray(camera["position_world_m"], float)
        target = np.asarray(camera["target_world_m"], float)
        forward = target - position
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        depth = float(np.linalg.norm(target - position))
        half_height = depth * np.tan(np.deg2rad(float(camera["fovy_deg"])) / 2)
        half_width = half_height * camera["resolution"][0] / camera["resolution"][1]
        corners = np.asarray([target + sx * half_width * right + sy * half_height * up
                              for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        lines = []
        for index in range(4):
            lines.extend((position, corners[index], corners[index], corners[(index + 1) % 4]))
        actor = self.plotter.add_lines(np.asarray(lines),
                                       color=tuple(self.cfg["ui"].get("camera_frustum_color_rgb", [0.62, 0.74, 0.80])),
                                       width=float(self.cfg["ui"].get("camera_frustum_line_width", 1.0)),
                                       connected=False, name="depth-camera-frustum")
        self.camera_actor = actor
        actor.SetVisibility(self._layer_visible["camera"])

    def set_ghost_pose(self, qpos, enabled: bool, color=(0.16, 0.48, 0.9)):
        if not enabled or qpos is None:
            for actor in self.ghost_actors:
                actor.SetVisibility(False)
            return
        if not self.ghost_actors:
            for geom_id, _ in self.robot_actors:
                original = self.robot_actors[len(self.ghost_actors)][1]
                mapper = original.GetMapper()
                ghost = vtk.vtkActor()
                ghost.SetMapper(mapper)
                ghost.GetProperty().SetColor(0.16, 0.48, 0.9)
                ghost.GetProperty().SetOpacity(0.18)
                ghost.GetProperty().SetLighting(False)
                ghost.PickableOff()
                self.plotter.add_actor(ghost, reset_camera=False, render=False)
                self.ghost_actors.append(ghost)
        for actor in self.ghost_actors:
            actor.GetProperty().SetColor(*color)
        ghost_data = mujoco.MjData(self.model)
        ghost_data.qpos[:len(qpos)] = np.asarray(qpos, float)
        mujoco.mj_forward(self.model, ghost_data)
        for (geom_id, _), actor in zip(self.robot_actors, self.ghost_actors):
            actor.SetUserMatrix(_matrix4(_world_pose(ghost_data.geom_xpos[geom_id],
                                                       ghost_data.geom_xmat[geom_id])))
            actor.SetVisibility(True)

    def view_preset(self, preset: str):
        table_center = np.asarray(self.cfg["table"]["center_world_m"], float)
        base = np.asarray(self.cfg["robot"]["base_pose_world"], float)
        target = np.array([(table_center[0] + base[0]) * 0.5,
                           (table_center[1] + base[1]) * 0.5,
                           float(self.cfg["table"]["height_m"]) + 0.55])
        distance = 4.2
        if preset == "top":
            position = target + np.array([0., 0., distance + 0.5])
            up = (0., 1., 0.)
        elif preset == "front":
            position = target + np.array([0., -distance, 0.65])
            up = (0., 0., 1.)
        else:
            position = target + np.array([distance * 0.72, -distance * 0.82, distance * 0.6])
            up = (0., 0., 1.)
        self.plotter.camera_position = [position, target, up]
        self.plotter.render()

    def close(self):
        try:
            self.plotter.close()
        finally:
            super().close()
