"""A separate, design-frame CAD workspace for weld seam authoring."""
from __future__ import annotations

from uuid import uuid4
import time
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtCore import Qt, Signal, QSize
from PySide6.QtGui import QAction, QColor, QIcon, QKeySequence, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QDockWidget, QMainWindow, QScrollArea, QToolBar, QWidget
import trimesh
import vtk

from weldit.core.path import SeamPath
from weldit.core.path_edit import (PathDocument, copy_path, extend_path, fillet_path,
                                  mirror_path, offset_path, rotate_path, translate_path, trim_path)
from weldit.core.path_geometry import (arc_path, circle_path, edge_trace_path, polyline_path,
                                       rectangle_path, spline_path)
from weldit.core.snaps import snap_point
from .drawing_panel import DrawingPanel
from .path_tool import seam_from_surface_points


def tool_icon(kind: str) -> QIcon:
    """Draw simple vector icons at runtime; no external icon files needed."""
    pix = QPixmap(30, 30)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QPen(QColor('#dce8f1'), 2.2, Qt.PenStyle.SolidLine,
                  Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    if kind in {'endpoint','midpoint','edge','nearest'}:
        p.drawLine(5,22,25,8)
        x,y={'endpoint':(5,22),'midpoint':(15,15),'edge':(21,11),'nearest':(15,15)}[kind]
        p.setBrush(QColor('#29d5dc'));p.drawEllipse(x-3,y-3,6,6)
    elif kind in {'center','quadrant'}:
        p.drawEllipse(5,5,20,20)
        x,y=(15,15) if kind=='center' else (15,5)
        p.setBrush(QColor('#29d5dc'));p.drawEllipse(x-3,y-3,6,6)
    elif kind=='intersection':
        p.drawLine(5,5,25,25);p.drawLine(25,5,5,25)
        p.setBrush(QColor('#29d5dc'));p.drawEllipse(12,12,6,6)
    elif kind in {'perpendicular','corner'}:
        p.drawLine(5,23,16,23);p.drawLine(16,23,16,7)
        if kind=='perpendicular':p.drawRect(12,19,4,4)
        else:p.setBrush(QColor('#29d5dc'));p.drawEllipse(13,20,6,6)
    elif kind=='none':p.drawEllipse(5,5,20,20);p.drawLine(7,23,23,7)
    elif kind in {'line', 'edge_trace', 'move', 'copy', 'offset', 'trim', 'extend'}:
        p.drawLine(5, 23, 25, 7)
        if kind in {'edge_trace', 'copy', 'offset'}: p.drawLine(8, 26, 28, 10)
    elif kind in {'polyline', 'spline', 'fillet'}:
        points = [(4,23),(12,9),(19,17),(27,5)]
        for a,b in zip(points,points[1:]): p.drawLine(*a,*b)
    elif kind in {'arc','rotate'}:
        p.drawArc(5, 5, 20, 20, 15*20, 15*160)
    elif kind == 'circle': p.drawEllipse(5,5,20,20)
    elif kind == 'rectangle': p.drawRect(5,7,20,16)
    elif kind == 'mirror':
        p.drawLine(15,3,15,27); p.drawLine(4,22,11,8); p.drawLine(19,8,26,22)
    else: p.drawEllipse(8,8,14,14)
    p.end()
    return QIcon(pix)


class CadViewport(QWidget):
    picked = Signal(object, int)
    hovered = Signal(object, int)

    def __init__(self, mesh: trimesh.Trimesh, cfg: dict, parent=None):
        super().__init__(parent)
        from PySide6.QtWidgets import QVBoxLayout
        self.mesh = mesh; self.cfg = cfg
        self.plotter = QtInteractor(self, auto_update=False)
        layout = QVBoxLayout(self); layout.setContentsMargins(0,0,0,0)
        layout.addWidget(self.plotter.interactor)
        self.plotter.set_background('#101922', top='#203341')
        faces = np.column_stack((np.full(len(mesh.faces),3),mesh.faces)).ravel()
        self.part_actor = self.plotter.add_mesh(pv.PolyData(mesh.vertices, faces),
            color='#adbcc7', smooth_shading=True, pickable=True,
            specular=.35, show_edges=False, name='design-mesh')
        self.plotter.add_axes(color='#d9e5ed')
        self.path_actors = []
        self.grid_actor = None
        self.snap_actor = self.plotter.add_mesh(
            pv.Sphere(radius=float(cfg['drawing']['hover_marker_radius_m'])),
            color=tuple(cfg['drawing']['hover_marker_color_rgb']),
            pickable=False, name='cad-snap-highlight')
        self.snap_actor.SetVisibility(False)
        self._press = None
        self._picking = False
        self._last_hover_time = 0.0
        self.picker = vtk.vtkCellPicker()
        self.picker.SetTolerance(float(cfg['ui']['picker_tolerance']))
        self.plotter.iren.add_observer('LeftButtonPressEvent', self._on_press)
        self.plotter.iren.add_observer('LeftButtonReleaseEvent', self._on_release)
        self.plotter.iren.add_observer('MouseMoveEvent', self._on_move)
        self.plotter.iren.add_observer('LeaveEvent', lambda *_: self.hovered.emit(None, -1))
        self.plotter.reset_camera()

    def _event_position(self):
        # PyVistaQt routes some release observers through the interactor style,
        # not the interactor. Always read the coordinates from the interactor.
        return self.plotter.iren.get_event_position()

    def _on_press(self, caller, event): self._press = self._event_position()

    def _on_move(self, caller, event):
        now=time.perf_counter()
        interval=float(self.cfg['drawing']['hover_interval_ms'])/1000
        if now-self._last_hover_time<interval:return
        self._last_hover_time=now
        x,y=self._event_position()
        if self.picker.Pick(int(x),int(y),0,self.plotter.renderer) and \
                self.picker.GetActor()==self.part_actor:
            self.hovered.emit(np.asarray(self.picker.GetPickPosition(),float),
                              int(self.picker.GetCellId()))
        else:
            self.hovered.emit(None,-1)

    def _on_release(self, caller, event):
        if self._press is None or not self._picking: return
        end = self._event_position()
        moved = np.linalg.norm(np.asarray(end)-np.asarray(self._press))
        self._press = None
        if moved > float(self.cfg['ui']['click_drag_threshold_px']): return
        if self.picker.Pick(int(end[0]),int(end[1]),0,self.plotter.renderer):
            if self.picker.GetActor() == self.part_actor:
                self.picked.emit(np.asarray(self.picker.GetPickPosition(),float),
                                 int(self.picker.GetCellId()))

    def set_picking(self, enabled: bool): self._picking = bool(enabled)

    def show_snap(self, point):
        if point is None:
            self.snap_actor.SetVisibility(False)
        else:
            self.snap_actor.SetPosition(*np.asarray(point,float).reshape(3))
            self.snap_actor.SetVisibility(True)
        self.plotter.render()

    def view(self, preset):
        center=np.asarray(self.mesh.bounds.mean(axis=0),float)
        distance=max(float(np.max(self.mesh.extents))*3,.3)
        if preset=='top': eye=center+np.array([0,0,distance]);up=(0,1,0)
        elif preset=='front': eye=center+np.array([0,-distance,0]);up=(0,0,1)
        else: eye=center+np.array([distance,-distance,distance]);up=(0,0,1)
        self.plotter.camera_position=[eye,center,up];self.plotter.render()

    def show_paths(self, paths):
        for actor in self.path_actors: self.plotter.remove_actor(actor,render=False)
        self.path_actors.clear()
        for path in paths:
            if len(path.waypoints)<2 or not path.enabled: continue
            points = np.asarray([w.p_part for w in path.waypoints],float)
            actor = self.plotter.add_mesh(pv.lines_from_points(points),color='#ffbc45',
                line_width=5,render_lines_as_tubes=True,pickable=False,
                name=f'cad-seam-{path.id}')
            self.path_actors.append(actor)
        self.plotter.render()

    def show_grid(self, plane, spacing, visible):
        if self.grid_actor is not None:
            self.plotter.remove_actor(self.grid_actor,render=False); self.grid_actor=None
        if visible and plane is not None:
            origin,u,v = plane
            extent=float(self.cfg['drawing']['sketch_grid_half_extent_m'])
            lines=[]
            for d in np.arange(-extent,extent+spacing*.5,spacing):
                lines.extend((origin+d*u-extent*v,origin+d*u+extent*v,
                              origin+d*v-extent*u,origin+d*v+extent*u))
            self.grid_actor=self.plotter.add_lines(np.asarray(lines),color='#53728a',
                width=1,connected=False,pickable=False,name='sketch-grid')
        self.plotter.render()


class CadEditor(QMainWindow):
    paths_changed = Signal(str, object)

    def __init__(self, design, mesh, cfg, parent=None):
        super().__init__(parent)
        self.design=design; self.mesh=mesh; self.cfg=cfg
        self.document=PathDocument([p if isinstance(p,SeamPath) else SeamPath.from_dict(p)
                                    for p in design.weld_paths])
        self.tool=None; self.points=[]; self.normals=[]; self.plane=None; self.plane_pick=False
        self.setWindowTitle(f"WeldIt Sketch — {design.name or design.mesh_path}")
        self.resize(1350,850)
        self.setStyleSheet('''QMainWindow,QDockWidget,QToolBar,QStatusBar {background:#192630;color:#e1eaf0;}
            QToolBar {border-bottom:1px solid #3d5869;spacing:4px;padding:5px;}
            QToolButton {background:#293d4b;border:1px solid #426073;border-radius:3px;padding:4px;color:#e1eaf0;}
            QToolButton:hover {background:#41617a;}
            QToolButton:checked {background:#126575;border:1px solid #43ebef;}
            QGroupBox,QLabel,QCheckBox {color:#e1eaf0;}
            QGroupBox {border:1px solid #426073;margin-top:8px;padding-top:8px;}
            QScrollArea,QWidget {background:#192630;} QPushButton,QComboBox,QDoubleSpinBox,QLineEdit,QListWidget {
            background:#2a3e4c;color:#e1eaf0;border:1px solid #557185;padding:3px;}''')
        self.viewport=CadViewport(mesh,cfg,self); self.setCentralWidget(self.viewport)
        self.panel=DrawingPanel(cfg,self)
        self.dock=QDockWidget('DRAWING / PROPERTIES',self)
        scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setWidget(self.panel)
        self.dock.setWidget(scroll);self.dock.setMinimumWidth(330)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea,self.dock)
        self.draw_actions={}
        self._make_toolbar('DRAW',[item[1] for item in DrawingPanel.TOOLS],self.start)
        self._make_toolbar('MODIFY',list(DrawingPanel.EDITS),self.choose_edit)
        snapbar=QToolBar('SNAP',self);snapbar.setIconSize(QSize(26,26))
        snapbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        snapbar.setMovable(False);self.addToolBar(Qt.ToolBarArea.BottomToolBarArea,snapbar)
        self.snap_actions={}
        self.feature_mesh=mesh.copy()
        self.feature_mesh.merge_vertices()
        for mode in ('nearest','endpoint','midpoint','center','quadrant','intersection',
                     'perpendicular','corner','edge','none'):
            action=QAction(tool_icon(mode),mode.title(),self)
            action.setCheckable(True);action.setToolTip(f'Snap: {mode.title()}')
            snapbar.addAction(action)
            action.triggered.connect(lambda _checked=False,value=mode:self.set_snap_mode(value))
            self.snap_actions[mode]=action
        configured_snaps = set(cfg['drawing'].get('active_snap_modes_default', []))
        configured_snaps.discard('none')
        for mode, action in self.snap_actions.items():
            action.setChecked(mode in configured_snaps)
        if not configured_snaps:
            self.snap_actions['none'].setChecked(True)
        self.panel.snap.setCurrentIndex(self.panel.snap.findData(
            next((mode for mode in self.active_snaps()), 'none')))
        viewbar=QToolBar('VIEW',self);self.addToolBar(viewbar)
        for preset in ('iso','top','front'):
            action=QAction(preset.title(),self)
            action.triggered.connect(lambda _checked=False,value=preset:self.viewport.view(value))
            viewbar.addAction(action)
        viewbar.addSeparator()
        finish=QAction('Finish path',self);finish.setShortcut(QKeySequence('Return'))
        finish.triggered.connect(self.finish);viewbar.addAction(finish)
        cancel=QAction('Cancel',self);cancel.setShortcut(QKeySequence('Escape'))
        cancel.triggered.connect(self.cancel);viewbar.addAction(cancel)
        advanced=QAction('Advanced properties',self);advanced.setCheckable(True)
        advanced.toggled.connect(self.dock.setVisible)
        viewbar.addAction(advanced)
        self.dock.visibilityChanged.connect(advanced.setChecked)
        self.dock.hide()
        for label, shortcut, handler in [('Undo','Ctrl+Z',self.undo), ('Redo','Ctrl+Y',self.redo)]:
            action=QAction(label,self)
            action.setShortcut(QKeySequence(shortcut))
            action.triggered.connect(handler)
            viewbar.addAction(action)
        done=QAction('Done',self);done.triggered.connect(self.close);viewbar.addAction(done)
        self.panel.draw_started.connect(self.start)
        self.panel.draw_finished.connect(self.finish)
        self.panel.draw_cancelled.connect(self.cancel)
        self.panel.set_plane_requested.connect(self.pick_plane)
        self.panel.numeric_point_requested.connect(self.numeric_point)
        self.panel.undo_requested.connect(self.undo)
        self.panel.redo_requested.connect(self.redo)
        self.panel.edit_requested.connect(self.edit)
        self.panel.delete_requested.connect(self.delete)
        self.panel.grid_changed.connect(self.update_grid)
        self.viewport.picked.connect(self.surface_pick)
        self.viewport.hovered.connect(self.surface_hover)
        self.refresh()
        self.viewport.view('iso')
        self.statusBar().showMessage('Orbit: left drag · Pan: middle drag · Zoom: wheel · Choose a drawing icon')

    def _make_toolbar(self,title,items,handler):
        bar=QToolBar(title,self);bar.setIconSize(QSize(30,30))
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        bar.setMovable(False);self.addToolBar(bar)
        for item in items:
            action=QAction(tool_icon(item),item.replace('_',' ').title(),self)
            if title=='DRAW':
                action.setCheckable(True)
                self.draw_actions[item]=action
            action.setToolTip(item.replace('_',' ').title())
            action.triggered.connect(lambda _checked=False,value=item:handler(value))
            bar.addAction(action)

    def refresh(self):
        self.panel.set_paths(self.document.paths,self.panel.selected_path_id())
        self.viewport.show_paths(self.document.paths)

    def _commit(self):
        self.paths_changed.emit(self.design.mesh_hash,list(self.document.paths))
        self.refresh()

    def start(self,tool):
        for name,action in self.draw_actions.items():
            action.setChecked(name==tool)
        self.panel.tool.setCurrentIndex(self.panel.tool.findData(tool))
        self.tool=str(tool);self.points=[];self.normals=[];self.plane_pick=False
        self.viewport.set_picking(True);self.panel.set_active(True)
        self.panel.set_status(f"{tool.replace('_',' ').title()}: click the STL surface")
        self.statusBar().showMessage(f"{tool.replace('_',' ').title()} active · click the STL surface · Enter finishes")

    def set_snap_mode(self,mode):
        if mode=='none':
            for action in self.snap_actions.values():
                action.setChecked(False)
        elif self.snap_actions[mode].isChecked():
            # Snap actions are intentionally non-exclusive: users can combine
            # modes and the nearest eligible landmark wins under the cursor.
            self.snap_actions['none'].setChecked(False)
        active=self.active_snaps()
        self.snap_actions['none'].setChecked(not active)
        display_mode = mode if mode in active else (active[-1] if active else 'none')
        self.panel.snap.setCurrentIndex(self.panel.snap.findData(display_mode))
        self.viewport.show_snap(None)
        self.statusBar().showMessage('Snaps off' if not active else
                                     'Active snaps: ' + ', '.join(active))

    def active_snaps(self):
        return [name for name,action in self.snap_actions.items()
                if name!='none' and action.isChecked()]

    def resolve_point(self, point):
        settings=self.panel.settings()
        point=self._track_point(point,settings)
        matches=[]
        active=self.active_snaps()
        for mode in active:
            if mode=='nearest':
                continue
            candidate,label,distance=snap_point(self.feature_mesh,point,mode,
                self.document.paths,settings['snap_tolerance_m'],
                feature_angle_deg=float(self.cfg['drawing']['edge_trace_feature_angle_deg']))
            if label!='none' and distance<=settings['snap_tolerance_m']:
                # Landmark snaps compete by cursor distance. A free surface pick
                # is only the fallback, since its mesh distance is always zero.
                priority={'edge':1}.get(label,0)
                matches.append((distance,priority,label,candidate))
        if matches:
            _,_,label,candidate=min(matches,key=lambda hit:hit[:2])
            return candidate,label
        if 'nearest' in active:
            candidate,label,_=snap_point(self.feature_mesh,point,'nearest',
                self.document.paths,settings['snap_tolerance_m'])
            return candidate,label
        return point,None

    def surface_hover(self,point,face_id):
        candidate,label=(self.resolve_point(point) if point is not None and
                         not self.plane_pick and self.active_snaps() else (None,None))
        self.viewport.show_snap(candidate if label else None)
        if label:
            self.statusBar().showMessage(f'{label.title()} snap · {self.tool or "Choose a drawing tool"}')
        elif self.tool:
            self.statusBar().showMessage(f'{self.tool.title()} · {len(self.points)} points · Esc cancels')
        elif not self.plane_pick:
            self.statusBar().showMessage('Choose a drawing tool')

    def choose_edit(self,operation):
        self.cancel()
        self.dock.show()
        index=self.panel.edit.findData(operation)
        self.panel.edit.setCurrentIndex(index)
        self.panel.set_status(f"Select a seam, set edit values, then Apply edit: {operation}")

    def cancel(self):
        for action in self.draw_actions.values():
            action.setChecked(False)
        self.viewport.show_snap(None)
        self.tool=None;self.points=[];self.normals=[];self.plane_pick=False
        self.viewport.set_picking(False);self.panel.set_active(False)

    def pick_plane(self):
        self.plane_pick=True;self.viewport.set_picking(True)
        self.panel.set_status('Click an STL face to set the sketch plane')

    def surface_pick(self,point,face_id):
        point=np.asarray(point,float)
        normal=np.asarray(self.mesh.face_normals[face_id],float).copy()
        if self.plane is None or self.plane_pick:
            axis=np.eye(3)[int(np.argmin(np.abs(normal)))]
            u=axis-np.dot(axis,normal)*normal;u/=np.linalg.norm(u)
            self.plane=(point.copy(),u,np.cross(normal,u))
            self.update_grid()
        if self.plane_pick:
            self.plane_pick=False;self.viewport.set_picking(bool(self.tool))
            self.panel.set_status('Sketch plane set from the picked face')
            return
        if self.tool: self.add_point(point,normal)

    def numeric_point(self,point):
        if not self.tool: return
        point=np.asarray(point,float)
        nearest,distance,faces=trimesh.proximity.closest_point_naive(self.mesh,point[None,:])
        if distance[0]>self.panel.settings()['snap_tolerance_m']:
            self.panel.set_status(f'Numeric point is {distance[0]*1000:.1f} mm from the STL');return
        self.add_point(nearest[0],np.asarray(self.mesh.face_normals[int(faces[0])]))

    def _track_point(self,point,settings):
        point=np.asarray(point,float)
        if self.plane is not None:
            origin,u,v=self.plane
            if self.points:
                anchor=self.points[-1];delta=point-anchor
                a,b=np.dot(delta,u),np.dot(delta,v)
                if settings['ortho']:
                    if abs(a)>=abs(b):b=0
                    else:a=0
                if settings['polar']:
                    inc=np.deg2rad(float(self.cfg['drawing']['polar_increment_deg']))
                    angle=round(np.arctan2(b,a)/inc)*inc;r=np.hypot(a,b)
                    a,b=r*np.cos(angle),r*np.sin(angle)
                point=anchor+a*u+b*v+np.dot(delta,np.cross(u,v))*np.cross(u,v)
            if self.panel.show_grid.isChecked():
                d=point-origin;s=settings['grid_spacing_m']
                point=origin+round(np.dot(d,u)/s)*s*u+round(np.dot(d,v)/s)*s*v
        return point

    def add_point(self,point,normal):
        point,_=self.resolve_point(point)
        self.points.append(np.asarray(point,float));self.normals.append(np.array(normal,float,copy=True))
        required={'line':2,'arc':3,'circle':2,'rectangle':2,'edge_trace':2}.get(self.tool)
        self.panel.set_status(f'{self.tool}: {len(self.points)} point(s) picked')
        if required and len(self.points)>=required:self.finish()

    def finish(self):
        if not self.tool:return
        settings=self.panel.settings();tool=self.tool
        try:
            points=self.points;spacing=settings['spacing_m'];tol=settings['snap_tolerance_m']
            options={'name':f'{tool.replace("_"," ").title()} seam','layer':settings['layer']}
            if tool=='line':
                base=seam_from_surface_points(self.mesh,*points,spacing,tol,
                    normal_start_part=self.normals[0],normal_end_part=self.normals[1],
                    corner_bisector_threshold_deg=float(self.cfg['ui']['corner_bisector_threshold_deg']))
                path=SeamPath(uuid4().hex[:12],base.waypoints,options['name'],layer=options['layer'])
            elif tool=='polyline':path=polyline_path(self.mesh,points,spacing,tol,**options)
            elif tool=='arc':path=arc_path(self.mesh,points,spacing,tol,**options)
            elif tool=='circle':path=circle_path(self.mesh,points[0],points[1],self.normals[0],spacing,tol,**options)
            elif tool=='rectangle':path=rectangle_path(self.mesh,*points,*self.plane,spacing,tol,**options)
            elif tool=='spline':path=spline_path(self.mesh,points,spacing,tol,
                samples_per_segment=int(self.cfg['drawing']['spline_samples_per_segment']),**options)
            elif tool=='edge_trace':path=edge_trace_path(self.mesh,*points,spacing,tol,
                feature_angle_deg=float(self.cfg['drawing']['edge_trace_feature_angle_deg']),**options)
            else:raise ValueError(tool)
            self.document.add(path);self._commit()
            self.panel.set_status(f'Saved {path.name}: {len(path.waypoints)} points on the STL')
        except Exception as error:self.panel.set_status(f'Draw failed: {error}')
        finally:self.cancel()
        self.statusBar().showMessage(self.panel.status.text())

    def update_grid(self,*_):
        self.viewport.show_grid(self.plane,self.panel.settings()['grid_spacing_m'],
                                self.panel.show_grid.isChecked())

    def _selected(self):
        key=self.panel.selected_path_id()
        path=next((p for p in self.document.paths if p.id==key),None)
        if path is None:raise ValueError('Select a seam in the path list')
        return path

    def edit(self,operation,values):
        try:
            path=self._selected();a,b,c=(float(values[k]) for k in ('a','b','c'))
            if operation=='move':out=translate_path(path,np.array([a,b,c])/1000)
            elif operation=='rotate':out=rotate_path(path,(a,b,c),np.mean([w.p_part for w in path.waypoints],axis=0))
            elif operation=='copy':
                out=copy_path(path,np.array([a,b,c])/1000,new_id=uuid4().hex[:12]);self.document.add(out);self._commit();return
            elif operation=='mirror':out=mirror_path(path,values['mirror_plane'],a/1000)
            elif operation=='offset':out=offset_path(self.mesh,path,a/1000,self.panel.settings()['snap_tolerance_m'])
            elif operation=='trim':out=trim_path(path,a/1000,b/1000)
            elif operation=='extend':out=extend_path(path,max(0,a)/1000,max(0,b)/1000)
            elif operation=='fillet':out=fillet_path(path,abs(a)/1000,
                int(self.cfg['drawing']['fillet_samples_per_corner']))
            elif operation=='set_layer':
                out=SeamPath(path.id,path.waypoints,path.name,path.joint_type,path.parameters,
                             path.travel_direction,path.enabled,self.panel.settings()['layer'])
            else:raise ValueError(operation)
            self.document.replace([out if p.id==path.id else p for p in self.document.paths]);self._commit()
        except Exception as error:self.panel.set_status(f'Edit failed: {error}')

    def delete(self,path_id):self.document.delete(path_id);self._commit()
    def undo(self):
        if self.document.undo():self._commit()
    def redo(self):
        if self.document.redo():self._commit()

    def closeEvent(self,event):
        self.viewport.plotter.close();super().closeEvent(event)
