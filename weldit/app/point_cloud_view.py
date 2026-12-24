"""Top-down 2D view of simulated depth points for selecting a part cluster."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QBrush, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget


class PointCloudView(QWidget):
    COLORS=(QColor("#41c7a0"),QColor("#e6ad3a"),QColor("#42a5d8"),QColor("#b38ae0"),QColor("#ef826e"))

    def __init__(self,table_center_xy,table_size_xy,pick_radius_px=14,parent=None):
        super().__init__(parent)
        cx,cy=table_center_xy; sx,sy=table_size_xy
        self.x_min=cx-sx/2-.03; self.x_max=cx+sx/2+.03
        self.y_min=cy-sy/2-.03; self.y_max=cy+sy/2+.03
        self.pick_radius_px=float(pick_radius_px)
        self.parts=[]
        self.selected_id=None
        self.hovered_id=None
        self.on_select=None
        self.on_hover=None
        self.setMinimumHeight(210)
        self.setMouseTracking(True)
        self.setToolTip("Select a detected part from the simulated camera point cloud")

    def set_parts(self,parts):
        self.parts=list(parts)
        self.update()

    def set_selection(self,selected_id,hovered_id):
        self.selected_id=selected_id; self.hovered_id=hovered_id
        self.update()

    def _plot_rect(self):
        margin=12
        bounds=QRectF(margin,margin,max(1,self.width()-2*margin),max(1,self.height()-2*margin))
        world_ratio=(self.x_max-self.x_min)/(self.y_max-self.y_min)
        if bounds.width()/bounds.height()>world_ratio:
            new_width=bounds.height()*world_ratio
            bounds.setLeft(bounds.center().x()-new_width/2); bounds.setWidth(new_width)
        else:
            new_height=bounds.width()/world_ratio
            bounds.setTop(bounds.center().y()-new_height/2); bounds.setHeight(new_height)
        return bounds

    def world_to_widget(self,p_world):
        return QPointF(*self._points_to_widget(np.asarray(p_world,float).reshape(1,-1))[0])

    def _points_to_widget(self,points_world):
        rect=self._plot_rect(); points=np.asarray(points_world,float)
        u=(points[:,0]-self.x_min)/(self.x_max-self.x_min)
        v=(self.y_max-points[:,1])/(self.y_max-self.y_min)
        return np.column_stack((rect.left()+u*rect.width(),rect.top()+v*rect.height()))

    def _nearest_instance(self,point_widget):
        best=None; best_distance=np.inf
        for part in self.parts:
            if part.instance_id is None or not len(part.points_world): continue
            projected=self._points_to_widget(part.points_world)
            delta=projected-np.array([point_widget.x(),point_widget.y()])
            distance=float(np.sqrt(np.min(np.einsum("ij,ij->i",delta,delta))))
            if distance<best_distance:
                best_distance=distance; best=part.instance_id
        return best if best_distance<=self.pick_radius_px else None

    def paintEvent(self,_event):
        painter=QPainter(self); painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(),QColor("#182229"))
        rect=self._plot_rect()
        painter.setPen(QPen(QColor("#81939b"),1))
        painter.setBrush(QBrush(QColor("#25333a")))
        painter.drawRoundedRect(rect,4,4)
        for i in range(1,6):
            x=rect.left()+rect.width()*i/6
            y=rect.top()+rect.height()*i/6
            painter.setPen(QPen(QColor("#3b4c54"),.7))
            painter.drawLine(QPointF(x,rect.top()),QPointF(x,rect.bottom()))
            painter.drawLine(QPointF(rect.left(),y),QPointF(rect.right(),y))
        color_index={part.instance_id:i%len(self.COLORS) for i,part in enumerate(self.parts) if part.instance_id}
        for part in self.parts:
            if part.instance_id is None:
                color=QColor("#a4adb0")
            else:
                color=QColor(self.COLORS[color_index[part.instance_id]])
            active=part.instance_id==self.selected_id
            hovered=part.instance_id==self.hovered_id
            color.setAlpha(255 if active or hovered or self.selected_id is None else 100)
            radius=2.3 if active or hovered else 1.65
            painter.setPen(QPen(color,radius*2,Qt.PenStyle.SolidLine,Qt.PenCapStyle.RoundCap))
            painter.drawPoints(QPolygonF([QPointF(float(x),float(y))
                                          for x,y in self._points_to_widget(part.points_world)]))
        painter.setPen(QColor("#bdc8cc")); painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawText(QRectF(8,2,self.width()-16,17),Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignVCenter,
                         "TOP-DOWN DEPTH CLOUD · click a cluster")

    def mouseMoveEvent(self,event):
        self.update_hover(event.position())
        super().mouseMoveEvent(event)

    def update_hover(self,point_widget):
        instance_id=self._nearest_instance(point_widget)
        if instance_id!=self.hovered_id:
            self.hovered_id=instance_id; self.update()
            if self.on_hover: self.on_hover(instance_id)

    def leaveEvent(self,event):
        if self.hovered_id is not None:
            self.hovered_id=None; self.update()
            if self.on_hover: self.on_hover(None)
        super().leaveEvent(event)

    def mouseReleaseEvent(self,event):
        if event.button()==Qt.MouseButton.LeftButton:
            instance_id=self._nearest_instance(event.position())
            if instance_id is not None and self.on_select: self.on_select(instance_id)
        super().mouseReleaseEvent(event)
