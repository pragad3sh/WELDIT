"""Build the UR10e welding cell MJCF from the pure Python scene."""
from __future__ import annotations
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import yaml
import mujoco
import trimesh
import coacd
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]


def _decompose(mesh_path: Path, mesh_digest: str) -> list[Path]:
    cache = ROOT / "assets" / "convex_cache" / mesh_digest
    cache.mkdir(parents=True, exist_ok=True)
    cached = sorted(cache.glob("piece_*.obj"))
    if cached: return cached
    mesh = trimesh.load(mesh_path, force="mesh")
    result = coacd.run_coacd(coacd.Mesh(mesh.vertices.astype(float), mesh.faces.astype(np.int32)))
    paths=[]
    for index, (vertices, faces) in enumerate(result):
        piece=trimesh.Trimesh(vertices=np.asarray(vertices), faces=np.asarray(faces), process=True)
        path=cache / f"piece_{index:03d}.obj"; piece.export(path); paths.append(path)
    if not paths: raise RuntimeError(f"CoACD returned no pieces for {mesh_path}")
    return paths


def _single_convex_hull(mesh_path: Path, mesh_digest: str) -> list[Path]:
    cache=ROOT/"assets"/"convex_cache"/mesh_digest
    cache.mkdir(parents=True,exist_ok=True)
    hull_path=cache/"single_convex_hull.obj"
    if not hull_path.exists():
        mesh=trimesh.load(mesh_path,force="mesh")
        mesh.convex_hull.export(hull_path)
    return [hull_path]


def _quat_wxyz_for_local_z(axis_local) -> list[float]:
    """Quaternion rotating a geom/site local +Z onto an explicit body axis."""
    z_axis=np.asarray(axis_local,float)
    z_axis/=np.linalg.norm(z_axis)
    x_axis=np.array([1.,0.,0.])
    if abs(float(np.dot(x_axis,z_axis)))>.98:
        x_axis=np.array([0.,1.,0.])
    x_axis-=np.dot(x_axis,z_axis)*z_axis
    x_axis/=np.linalg.norm(x_axis)
    y_axis=np.cross(z_axis,x_axis)
    R_body_site=np.column_stack((x_axis,y_axis,z_axis))
    q_xyzw=Rotation.from_matrix(R_body_site).as_quat()
    return np.r_[q_xyzw[3],q_xyzw[:3]].tolist()


def build_scene(scene, config_path: Path | None = None, part_collision_mode: str = "coacd"):
    if part_collision_mode not in {"coacd","single_hull"}: raise ValueError(part_collision_mode)
    cfg=yaml.safe_load((config_path or ROOT/"config"/"weldit.yaml").read_text(encoding="utf-8"))
    robot_dir=ROOT/cfg["robot"]["menagerie_dir"]/"universal_robots_ur10e"
    model_xml=ET.parse(robot_dir/"ur10e.xml").getroot()
    model_xml.find("compiler").set("meshdir", str(robot_dir/"assets"))
    # Keep robot visuals separate from part visuals so the depth camera can
    # suppress the arm without losing the workpieces.
    for geom in model_xml.findall(".//geom"):
        if geom.get("group")=="2": geom.set("group","1")
    world=model_xml.find("worldbody")
    world.find("body[@name='base']").set("pos"," ".join(map(str,cfg["robot"]["base_pose_world"])))
    robot_cfg=cfg["robot"]
    base_x,base_y,_=robot_cfg["base_pose_world"]
    stand_h=robot_cfg["stand_height_m"]
    ET.SubElement(world,"geom",{"name":"robot_pedestal","type":"cylinder","pos":f"{base_x} {base_y} {stand_h/2}","size":f"{robot_cfg['stand_radius_m']} {stand_h/2}","rgba":".16 .20 .24 1","contype":"1","conaffinity":"1"})
    top_h=robot_cfg["stand_top_thickness_m"]
    ET.SubElement(world,"geom",{"name":"robot_pedestal_top","type":"cylinder","pos":f"{base_x} {base_y} {stand_h-top_h/2}","size":f"{robot_cfg['stand_top_radius_m']} {top_h/2}","rgba":".28 .32 .35 1","contype":"1","conaffinity":"1"})
    style=cfg["presentation"]
    visual=ET.SubElement(model_xml,"visual")
    ET.SubElement(visual,"global",{"offwidth":str(style["resolution"][0]),"offheight":str(style["resolution"][1])})
    ET.SubElement(visual,"quality",{"offsamples":"4","shadowsize":"4096"})
    ET.SubElement(visual,"map",{"shadowclip":".25","shadowscale":".9"})
    ET.SubElement(visual,"headlight",{"ambient":".3 .3 .3","diffuse":".5 .5 .5","specular":".15 .15 .15"})
    assets=model_xml.find("asset")
    ET.SubElement(assets,"texture",{"name":"studio_sky","type":"skybox","builtin":"gradient","rgb1":".62 .69 .77","rgb2":".88 .9 .93","width":"512","height":"3072"})
    ET.SubElement(world,"light",{"name":"fill_light","pos":"2 1 3","dir":"-1 0 -1","diffuse":".45 .48 .52","castshadow":"false"})
    ET.SubElement(world,"light",{"name":"key_light","pos":"-1 -1 2.5","dir":"0 0 -1","directional":"true","diffuse":".8 .8 .8","ambient":".3 .3 .3"})
    world.append(ET.Element("geom", {"name":"ground", "type":"plane", "pos":"0 0 0", "size":"0 0 .1", "rgba":".25 .28 .3 1"}))
    table=cfg["table"]; sx,sy=table["size_m"]; h=table["height_m"]
    center=np.asarray(cfg["table"].get("center_world_m", [.45,0,h-.025]),float)
    ET.SubElement(world,"geom",{"name":"weld_table","type":"box","pos":f"{center[0]} {center[1]} {h-.025}","size":f"{sx/2} {sy/2} .025","rgba":".22 .25 .28 1"})
    leg=style["table_leg_half_width_m"]
    inset=style["table_leg_inset_m"]
    for ix in (-1,1):
        for iy in (-1,1):
            x=center[0]+ix*(sx/2-inset); y=center[1]+iy*(sy/2-inset)
            ET.SubElement(world,"geom",{"name":f"table_leg_{ix}_{iy}","type":"box","pos":f"{x} {y} {(h-.05)/2}","size":f"{leg} {leg} {(h-.05)/2}","rgba":".12 .16 .20 1"})
    camera_cfg=cfg["camera"]
    p_world_camera=np.asarray(camera_cfg["position_world_m"],float)
    target=np.asarray(camera_cfg["target_world_m"],float)
    z_axis=(p_world_camera-target)/np.linalg.norm(p_world_camera-target)
    x_axis=np.cross(np.array([0.,0.,1.]),z_axis)
    x_axis/=np.linalg.norm(x_axis)
    y_axis=np.cross(z_axis,x_axis)
    quat_xyzw=Rotation.from_matrix(np.column_stack((x_axis,y_axis,z_axis))).as_quat()
    quat_wxyz=np.r_[quat_xyzw[3],quat_xyzw[:3]]
    mount=ET.SubElement(world,"body",{"name":"depth_camera_mount","pos":" ".join(map(str,p_world_camera))})
    ET.SubElement(mount,"geom",{"name":"depth_camera_housing","type":"box","pos":"0 0 0.035","size":".075 .055 .035","rgba":".12 .16 .20 1","contype":"0","conaffinity":"0"})
    ET.SubElement(mount,"geom",{"name":"depth_camera_bracket","type":"capsule","fromto":"0 0 0.06 0 0 0.30","size":".014","rgba":".28 .32 .35 1","contype":"0","conaffinity":"0"})
    ET.SubElement(mount,"camera",{"name":"depth_top","pos":"0 0 0","quat":" ".join(map(str,quat_wxyz)),"fovy":str(camera_cfg["fovy_deg"])})
    if "second_view" in camera_cfg:
        second=camera_cfg["second_view"]
        second_position=np.asarray(second["position_world_m"],float)
        second_target=np.asarray(second["target_world_m"],float)
        z_second=(second_position-second_target)/np.linalg.norm(second_position-second_target)
        x_second=np.cross(np.array([0.,0.,1.]),z_second);x_second/=np.linalg.norm(x_second)
        y_second=np.cross(z_second,x_second)
        q_xyzw=Rotation.from_matrix(np.column_stack((x_second,y_second,z_second))).as_quat()
        q_wxyz=np.r_[q_xyzw[3],q_xyzw[:3]]
        body=ET.SubElement(world,"body",{"name":"depth_second_mount","pos":" ".join(map(str,second_position))})
        ET.SubElement(body,"camera",{"name":"depth_second","pos":"0 0 0","quat":" ".join(map(str,q_wxyz)),"fovy":str(camera_cfg["fovy_deg"])})
    # The bundled torch mesh is a visual proxy. Functional points are
    # configured separately so TCP, contact-tip and nozzle positions remain
    # explicit and independent of the mesh tessellation.
    wrist=model_xml.find(".//body[@name='wrist_3_link']")
    tc=cfg["torch"]
    torch=ET.SubElement(wrist,"body",{"name":"mig_torch","pos":" ".join(map(str,tc["mount_pos_m"])),"quat":"-1 1 0 0"})
    torch_mesh=(ROOT/tc["mesh_path"]).resolve()
    mesh_name="weld_torch_visual"
    ET.SubElement(model_xml.find("asset"),"mesh",{"name":mesh_name,"file":str(torch_mesh)})
    ET.SubElement(torch,"geom",{"name":"torch_visual_mesh","type":"mesh","mesh":mesh_name,"rgba":".58 .57 .53 1","contype":"0","conaffinity":"0","group":"1"})
    ET.SubElement(torch,"geom",{"name":"torch_grip_collision","type":"cylinder","pos":" ".join(map(str,tc["collision_grip_center_local_m"])),"size":f"{tc['collision_grip_radius_m']} {tc['collision_grip_half_length_m']}","rgba":".08 .08 .08 1","contype":"1","conaffinity":"1"})
    for i,segment in enumerate(tc["collision_shaft_segments_local_m"]):
        ET.SubElement(torch,"geom",{"name":f"torch_shaft_collision_{i}","type":"capsule","fromto":" ".join(map(str,segment)),"size":str(tc["collision_shaft_radius_m"]),"rgba":".35 .35 .35 1","contype":"1","conaffinity":"1"})
    tip_axis=np.asarray(tc["tcp_axis_body_local"],float)
    tip_axis/=np.linalg.norm(tip_axis)
    tcp_quat=_quat_wxyz_for_local_z(tip_axis)
    nozzle_end=np.asarray(tc["nozzle_end_local_m"],float)
    nozzle_length=float(tc["nozzle_collision_length_m"])
    nozzle_center=nozzle_end-.5*nozzle_length*tip_axis
    ET.SubElement(torch,"geom",{"name":"torch_nozzle_collision","type":"cylinder",
        "pos":" ".join(map(str,nozzle_center)),"quat":" ".join(map(str,tcp_quat)),
        "size":f"{tc['nozzle_collision_radius_m']} {nozzle_length/2}",
        "rgba":".46 .47 .48 1","contype":"1","conaffinity":"1"})
    # Bright, small collisionless marker is visible in both MuJoCo and VTK views.
    ET.SubElement(torch,"geom",{"name":"wire_tip_marker","type":"sphere",
        "pos":" ".join(map(str,tc["wire_tip_local_m"])),
        "size":str(tc["wire_tip_marker_radius_m"]),"rgba":"1 .25 .02 1",
        "contype":"0","conaffinity":"0","group":"1"})
    for geom in torch.findall("geom"):
        if "collision" in geom.get("name",""): geom.set("group","3")
    ET.SubElement(torch,"site",{"name":"tcp","pos":" ".join(map(str,tc["wire_tip_local_m"])),
        "quat":" ".join(map(str,tcp_quat)),"size":".001","rgba":"1 .25 .02 1"})
    ET.SubElement(torch,"site",{"name":"wire_tip","pos":" ".join(map(str,tc["wire_tip_local_m"])),
        "size":".001","rgba":"1 .25 .02 1"})
    ET.SubElement(torch,"site",{"name":"contact_tip","pos":" ".join(map(str,tc["contact_tip_local_m"])),
        "size":".001","rgba":".1 .8 .2 1"})
    ET.SubElement(torch,"site",{"name":"nozzle_end","pos":" ".join(map(str,nozzle_end)),
        "size":".001","rgba":".2 .5 1 1"})
    physical_parts=[("workpiece",item.id,item.design_hash,item.T_world_part)
                    for item in getattr(scene,"workpieces",{}).values()]
    for kind,part_id,design_hash,T_values in physical_parts:
        design=scene.designs[design_hash]
        T=np.asarray(T_values,float)
        mesh_path=(ROOT/design.mesh_path).resolve()
        visual_name=f"{kind}_visual_{part_id}"
        ET.SubElement(assets,"mesh",{"name":visual_name,"file":str(mesh_path)})
        quat=trimesh.transformations.quaternion_from_matrix(T)
        ET.SubElement(world,"geom",{"name":visual_name,"type":"mesh","mesh":visual_name,
            "pos":" ".join(map(str,T[:3,3])),"quat":" ".join(map(str,quat)),
            "rgba":".53 .56 .59 1","contype":"0","conaffinity":"0","group":"2"})
        collision_meshes=_decompose(mesh_path,design.mesh_hash) if part_collision_mode=="coacd" else _single_convex_hull(mesh_path,design.mesh_hash)
        collision_prefix="workpiece" if kind=="workpiece" else "part"
        for index,path in enumerate(collision_meshes):
            name=f"{collision_prefix}_{part_id}_{index}"
            ET.SubElement(model_xml.find("asset"),"mesh",{"name":name,"file":str(path)})
            quat=trimesh.transformations.quaternion_from_matrix(T)
            ET.SubElement(world,"geom",{"name":name,"type":"mesh","mesh":name,
                "pos":" ".join(map(str,T[:3,3])),"quat":" ".join(map(str,quat)),
                "rgba":".45 .48 .5 1","contype":"1","conaffinity":"1"})
    for geom in world.findall("geom"):
        name=geom.get("name","")
        if ((name.startswith("part_") and not name.startswith("part_visual_")) or
                (name.startswith("workpiece_") and not name.startswith("workpiece_visual_"))):
            geom.set("group","3")
    xml=ET.tostring(model_xml,encoding="unicode")
    return mujoco.MjModel.from_xml_string(xml)
