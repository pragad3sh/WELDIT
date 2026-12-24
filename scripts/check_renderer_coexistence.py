"""Render once with MuJoCo and VTK in the same process."""
from __future__ import annotations
import os
os.environ.setdefault("PYVISTA_OFF_SCREEN","true")
from pathlib import Path
import sys
import mujoco
import pyvista as pv

ROOT=Path(__file__).resolve().parents[1]


def main():
    model=mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom type='sphere' size='.1'/></worldbody></mujoco>")
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    renderer=mujoco.Renderer(model,width=320,height=240)
    renderer.update_scene(data)
    mj_image=renderer.render()
    plotter=pv.Plotter(off_screen=True,window_size=(320,240))
    plotter.add_mesh(pv.Sphere(radius=.1),color="orange")
    vtk_image=plotter.screenshot(return_img=True)
    plotter.close();renderer.close()
    if mj_image.shape[:2]!=(240,320) or vtk_image.shape[:2]!=(240,320):
        raise RuntimeError(f"unexpected renderer image sizes: {mj_image.shape}, {vtk_image.shape}")
    print(f"MuJoCo+VTK same-process render PASS: MuJoCo {mj_image.shape}, VTK {vtk_image.shape}")


if __name__=="__main__":main()
