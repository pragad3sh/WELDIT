"""Capture the live single-part MuJoCo app for visual review."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import mujoco
from PySide6.QtWidgets import QApplication
from weldit.app.window import create_window

app=QApplication.instance() or QApplication(sys.argv)
window=create_window()
window.show()
app.processEvents()
window.render_frame()
app.processEvents()
out=ROOT/"assets"/"single_part_workcell.png"
if not window.grab().save(str(out)):
    raise RuntimeError(f"Could not save {out}")
if len(window.scene.instances)!=1:
    raise AssertionError("Live workcell must contain one part")
base_id=mujoco.mj_name2id(window.model,mujoco.mjtObj.mjOBJ_BODY,"base")
base_z=float(window.model.body_pos[base_id,2])
stand_z=float(window.cfg["robot"]["stand_height_m"])
if abs(base_z-stand_z)>1e-6:
    raise AssertionError(f"Base at {base_z} m, pedestal top at {stand_z} m")
print(f"Saved {out}")
print(f"parts={len(window.scene.instances)} robot_base_z={base_z:.3f} pedestal_top_z={stand_z:.3f}")
window.close()
