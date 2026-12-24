"""Task 4 smoke check: different uploaded CAD and scanned simulation part."""
from pathlib import Path
import sys
import mujoco
import numpy as np
import trimesh
from PySide6.QtWidgets import QApplication

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from weldit.app.window import create_window
from weldit.core.cad_import import import_part
from weldit.core.scene import Scene
from weldit.sim.scene_builder import build_scene
from weldit.sim.depth_camera import capture_rgbd, unproject_depth, table_pixel_mask
from weldit.app.depth_display import depth_grayscale


def main():
    app=QApplication.instance() or QApplication(sys.argv)
    window=create_window()
    window.show()
    app.processEvents()
    t_hash=next(iter(window.scene.designs))
    design,extents=import_part(ROOT/"assets"/"parts"/"l_bracket.stl",ROOT,"m")
    assert design.mesh_hash!=t_hash
    assert len(window.scene.instances)==1
    assert next(iter(window.scene.instances.values())).design_hash==t_hash
    window.uploaded_design=design
    window.upload_label.setText(f"Uploaded L-bracket · {', '.join(f'{v*1000:.0f}' for v in extents)} mm\nSimulated T-joint unchanged")
    window.capture_scan()
    assert len(window.scan_points)>100
    assert window.rgb_label.pixmap() is not None
    assert window.depth_label.pixmap() is not None
    depth=window.last_depth
    world_pixels=unproject_depth(window.model,window.data,depth)
    mask=table_pixel_mask(world_pixels,window.cfg)
    gray_5,near,far=depth_grayscale(depth,mask,.005)
    gray_20,_,_=depth_grayscale(depth,mask,.020)
    assert np.count_nonzero(gray_5!=gray_20)>0
    assert len(np.unique(gray_5[gray_5>0]))>=3
    assert far>near
    window.depth_range.setValue(20)
    assert window.depth_label.pixmap() is not None
    window.depth_range.setValue(5)
    cloud=np.asarray(window.scan_points)
    assert np.percentile(cloud[:,2],1)>window.cfg["table"]["height_m"]-.01
    expected=trimesh.load(ROOT/"assets"/"parts"/"t_joint.stl",force="mesh").extents
    lower=np.percentile(cloud,[.5],axis=0)[0]
    upper=np.percentile(cloud,[99.5],axis=0)[0]
    observed=upper-lower
    assert np.all(np.abs(observed[:2]-expected[:2])<.012), (observed,expected)
    assert abs(upper[2]-(window.cfg["table"]["height_m"]+expected[2]))<.012
    camera_id=mujoco.mj_name2id(window.model,mujoco.mjtObj.mjOBJ_CAMERA,"depth_top")
    p_camera=np.asarray(window.data.cam_xpos[camera_id])
    R_world_camera=np.asarray(window.data.cam_xmat[camera_id]).reshape(3,3)
    width,height=window.cfg["camera"]["resolution"]
    fy=height/(2*np.tan(np.deg2rad(window.cfg["camera"]["fovy_deg"])/2))
    cx,cy,table_z=window.cfg["table"]["center_world_m"]
    sx,sy=window.cfg["table"]["size_m"]
    for x in (cx-sx/2,cx+sx/2):
        for y in (cy-sy/2,cy+sy/2):
            p_local=(np.array([x,y,table_z])-p_camera)@R_world_camera
            z=-p_local[2]
            u=(width-1)/2+fy*p_local[0]/z
            v=(height-1)/2-fy*p_local[1]/z
            assert 0<u<width and 0<v<height, (u,v)
    window.inspect_cloud()
    app.processEvents()
    assert window.cloud_window is not None and window.cloud_window.isVisible()
    empty_model=build_scene(Scene())
    empty_data=mujoco.MjData(empty_model)
    mujoco.mj_forward(empty_model,empty_data)
    _,_,empty_points=capture_rgbd(empty_model,empty_data)
    assert len(empty_points)==0, f"Empty table produced {len(empty_points)} elevated points"
    app.processEvents()
    out=ROOT/"assets"/"rgbd_upload_preview.png"
    assert window.grab().save(str(out))
    print(f"PASS: independent L-bracket upload, angled T-joint scan {len(cloud)} points, footprint error mm {((observed[:2]-expected[:2])*1000).round(2)}, four table corners in view, empty scan {len(empty_points)} points; {out}")
    window.close()


if __name__=="__main__":
    main()
