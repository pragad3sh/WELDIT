"""Exercise the real design margin with two geometrically similar plate models."""
from pathlib import Path
import sys
import numpy as np
import trimesh
import yaml

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.eval_registration import make_scan,camera_basis
from weldit.core.scene import PartDesign,Scene,mesh_hash
from weldit.core.registration import match_scene_designs,render_expected_depth,_visible_surface_errors


def _plain_and_notched():
    plain=trimesh.creation.box(extents=(.30,.20,.05));plain.apply_translation([0,0,.025])
    # Preserve the complete top and upper sides; remove a 30x30 mm corner from
    # the underside on the side facing away from the camera.
    top=trimesh.creation.box(extents=(.30,.20,.035));top.apply_translation([0,0,.0325])
    low_a=trimesh.creation.box(extents=(.27,.20,.015));low_a.apply_translation([-.015,0,.0075])
    low_b=trimesh.creation.box(extents=(.03,.17,.015));low_b.apply_translation([.135,-.015,.0075])
    notched=trimesh.util.concatenate((top,low_a,low_b))
    return plain,notched


def run_case():
    cfg=yaml.safe_load((ROOT/"config"/"weldit.yaml").read_text(encoding="utf-8"))
    asset_dir=ROOT/"assets"/"parts";asset_dir.mkdir(parents=True,exist_ok=True)
    plain,notched=_plain_and_notched()
    plain_path=asset_dir/"a8_plain_plate.stl";notched_path=asset_dir/"a8_notched_plate.stl"
    plain.export(plain_path);notched.export(notched_path)
    plain_hash=mesh_hash(plain_path.read_bytes());notched_hash=mesh_hash(notched_path.read_bytes())
    meshes={plain_hash:plain,notched_hash:notched}
    scene=Scene()
    for digest,path in ((plain_hash,plain_path),(notched_hash,notched_path)):
        scene.add_design(PartDesign(digest,path.relative_to(ROOT).as_posix()))
    T_world_part=np.eye(4);T_world_part[:3,3]=[-.50,0.,cfg["table"]["height_m"]]
    camera,R_world_camera=camera_basis(cfg)
    points,_,_=make_scan(plain,T_world_part,cfg,np.random.default_rng(202608),cfg["camera"]["noise_std_m"])
    match_cfg=dict(cfg["registration"],camera_position_world_m=camera,camera_rotation_world=R_world_camera,
        camera_fovy_deg=cfg["camera"]["fovy_deg"],camera_resolution=cfg["camera"]["resolution"])
    match_cfg["depth_image"]=render_expected_depth(plain,T_world_part,match_cfg)
    fractions=[]
    for digest,mesh in meshes.items():
        missing,empty=_visible_surface_errors(mesh,T_world_part,points,match_cfg)
        fractions.append((digest,missing,empty))
    results=match_scene_designs(scene,meshes,points,cfg["table"]["height_m"],match_cfg)
    return results,fractions,match_cfg["design_score_margin"]


def main():
    results,fractions,required_margin=run_case()
    for digest,missing,empty in fractions:
        print(f"design_hash={digest[:12]} missing={missing:.4f} empty={empty:.4f}")
    for result in results:
        print(f"cluster={result.cluster_index} status={result.status} design={result.design_id} gap={result.score_margin:.6f} candidates="+
              str([(item.design_id,round(item.score,6)) for item in result.candidates]))
    print(f"required margin={required_margin:.3f}")
    if len(results)!=1 or results[0].status!="AMBIGUOUS" or len(results[0].candidates)!=2:
        raise SystemExit("plate/notch margin case did not return AMBIGUOUS with both designs")


if __name__=="__main__":main()
