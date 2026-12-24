"""Smoke check for the revised single-part MuJoCo workcell."""
from pathlib import Path
import argparse
import sys
import mujoco
from PySide6.QtWidgets import QApplication

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from weldit.app.window import create_window


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--save-preview",action="store_true")
    args=parser.parse_args()
    app=QApplication.instance() or QApplication(sys.argv)
    window=create_window()
    window.show()
    app.processEvents()
    if len(window.scene.instances)!=1:
        raise AssertionError("Expected exactly one workpiece")
    base_id=mujoco.mj_name2id(window.model,mujoco.mjtObj.mjOBJ_BODY,"base")
    base_z=float(window.model.body_pos[base_id,2])
    stand_z=float(window.cfg["robot"]["stand_height_m"])
    if abs(base_z-stand_z)>1e-6:
        raise AssertionError(f"Robot base {base_z} m is above stand top {stand_z} m")
    start_azimuth=float(window.camera.azimuth)
    window._change_camera(30,10,120)
    if float(window.camera.azimuth)==start_azimuth:
        raise AssertionError("Orbit camera did not move")
    if window.image.pixmap() is None:
        raise AssertionError("MuJoCo did not render a frame")
    window.reset_camera()
    app.processEvents()
    if args.save_preview:
        out=ROOT/"assets"/"single_part_workcell.png"
        if not window.grab().save(str(out)):
            raise RuntimeError(f"Cannot save {out}")
        print(f"Saved {out}")
    print(f"PASS: one T-joint, MuJoCo frame, orbit/zoom, robot base z={base_z:.3f} m, stand top z={stand_z:.3f} m")
    window.close()


if __name__=="__main__":
    main()
