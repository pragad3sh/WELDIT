"""Open the live single-part RGB-D registration review UI."""
from pathlib import Path
import sys
import numpy as np
from PySide6.QtWidgets import QApplication
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from weldit.core.scene import PartDesign,mesh_hash
from weldit.app.window import create_window


def main():
    app=QApplication.instance() or QApplication(sys.argv)
    ui=create_window()
    mesh_path=ROOT/"assets"/"parts"/"t_joint.stl"
    digest=mesh_hash(mesh_path.read_bytes())
    ui.uploaded_design=PartDesign(digest,mesh_path.relative_to(ROOT).as_posix())
    ui.upload_label.setText(f"Uploaded T-joint · design {digest[:12]}")
    ui.show()
    app.processEvents()
    ui.capture_scan()
    ui.match_uploaded_model()
    app.processEvents()
    overlay_path=ROOT/"assets"/"registration_alignment_review.png"
    plotter=ui.registration_plotter
    plotter.screenshot(str(overlay_path))
    original_position=np.asarray(plotter.camera.position,float).copy()
    original_focal=np.asarray(plotter.camera.focal_point,float).copy()
    original_up=np.asarray(plotter.camera.up,float).copy()
    center=np.mean(ui.scan_points,axis=0)
    direction=original_position-original_focal
    plotter.camera.focal_point=center
    plotter.camera.position=center+direction*.45
    plotter.camera.up=original_up
    plotter.render()
    closeup_path=ROOT/"assets"/"registration_alignment_closeup.png"
    plotter.screenshot(str(closeup_path))
    plotter.camera.position=original_position
    plotter.camera.focal_point=original_focal
    plotter.camera.up=original_up
    plotter.render()
    controls_path=ROOT/"assets"/"registration_controls_review_latest.png"
    ui.grab().save(str(controls_path))
    print(f"Status: {ui.registration.status}")
    print(f"Support: {ui.registration.overlap_fraction:.1%}")
    print(f"Candidate orientations: {len(ui.registration.candidate_poses)}")
    print(f"Overlay: {overlay_path}")
    print(f"Close-up: {closeup_path}")
    print(f"Controls: {controls_path}")
    return app.exec()


if __name__=="__main__":
    raise SystemExit(main())
