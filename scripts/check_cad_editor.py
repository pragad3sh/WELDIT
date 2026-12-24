"""Check the separate STL sketch window without creating a table instance."""
from __future__ import annotations
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import sys
from pathlib import Path
import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication,QToolBar

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from weldit.app.window import WeldItWindow
from weldit.core.cad_import import import_part
from weldit.core.surface import seam_surface_distances

NATIVE_CLICK='--native-click' in sys.argv


def main():
    app=QApplication.instance() or QApplication(sys.argv)
    window=WeldItWindow()
    try:
        design,_=import_part(ROOT/'assets'/'parts'/'t_joint.stl',ROOT,'m')
        window.app_state.add_design(design)
        window.uploaded_design_hash=design.mesh_hash
        window.open_cad_editor();editor=window._cad_editors[design.mesh_hash]
        app.processEvents()
        assert editor.isVisible() and not window.scene.instances and not window.scene.workpieces
        assert not editor.dock.isVisible()
        assert editor.viewport.part_actor is not None
        bars=editor.findChildren(QToolBar)
        assert len(bars)>=3
        assert all(not action.icon().isNull() for action in bars[0].actions())
        renderer=editor.viewport.plotter.renderer
        renderer.SetWorldPoint(.08,0,.02,1)
        renderer.WorldToDisplay()
        x,y,_=renderer.GetDisplayPoint()
        picked=editor.viewport.picker.Pick(int(x),int(y),0,renderer)
        assert picked and editor.viewport.picker.GetActor()==editor.viewport.part_actor
        bars[0].actions()[0].trigger()
        assert editor.tool=='line'
        def click_surface(p_part):
            renderer=editor.viewport.plotter.renderer
            renderer.SetWorldPoint(*np.asarray(p_part,float),1)
            renderer.WorldToDisplay()
            x,y,_=renderer.GetDisplayPoint()
            widget=editor.viewport.plotter.interactor
            ratio=widget.devicePixelRatioF()
            QTest.mouseClick(widget,Qt.MouseButton.LeftButton,
                             Qt.KeyboardModifier.NoModifier,
                             QPoint(round(x/ratio),widget.height()-1-round(y/ratio)))
            app.processEvents()
        if NATIVE_CLICK:
            assert editor.viewport.plotter.iren.interactor.GetSize() != (0,0), \
                'native click check requires a visible Qt/VTK window'
            click_surface((.02,-.015,.02))
            assert len(editor.points)==1, f'first real Qt click was not picked: {editor.panel.status.text()}'
            click_surface((.02,.015,.02))
        else:
            editor.add_point(np.array([.02,-.015,.02]),np.array([0,0,1]))
            editor.add_point(np.array([.02,.015,.02]),np.array([1,0,0]))
        assert len(design.weld_paths)==1,editor.panel.status.text()
        seam=design.weld_paths[0]
        error_mm=float(np.max(seam_surface_distances(editor.mesh,seam,np.eye(4))))*1000
        assert error_mm<.5
        editor.snap_actions['midpoint'].trigger()
        editor.snap_actions['nearest'].trigger()
        assert editor.active_snaps()==['nearest','midpoint']
        assert editor.panel.snap.currentData()=='nearest'
        midpoint=(np.asarray(seam.waypoints[0].p_part)+
                  np.asarray(seam.waypoints[1].p_part))*.5
        editor.surface_hover(midpoint,0)
        assert editor.viewport.snap_actor.GetVisibility()
        assert np.linalg.norm(np.asarray(editor.viewport.snap_actor.GetPosition())-midpoint)<1e-6
        editor.start('polyline')
        editor.add_point(midpoint+np.array([.001,0,0]),np.array([0,0,1]))
        assert np.linalg.norm(editor.points[-1]-midpoint)<1e-9
        editor.cancel()
        editor.undo();assert len(design.weld_paths)==0
        editor.redo();assert len(design.weld_paths)==1
        assert window.app_state.plan_stale
        print(f'CAD editor PASS: one STL only; icon selects Line; ' +
              ('native Qt click events, ' if NATIVE_CLICK else '') +
              f'two simultaneous '
              f'snaps and exact hover/click marker PASS; {len(seam.waypoints)} seam points; '
              f'surface max={error_mm:.9f} mm; undo/redo and AppState update PASS')
    finally:
        window.close();app.processEvents()


if __name__=='__main__':main()
