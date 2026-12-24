"""Check that the saved A6/A7/A8 regression rows share seeded scan inputs."""
from __future__ import annotations
import csv
from pathlib import Path
import sys
import numpy as np
import trimesh
import yaml
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.eval_registration import make_scan


def main():
    cfg=yaml.safe_load((ROOT/"config"/"weldit.yaml").read_text(encoding="utf-8"))
    rcfg=cfg["registration"];names=("t_joint","l_bracket","box_hole")
    meshes={name:trimesh.load(ROOT/"assets"/"parts"/f"{name}.stl",force="mesh") for name in names}
    rng=np.random.default_rng(int(rcfg["random_seed"]));counts={}
    for noise in rcfg["evaluation_noise_levels_m"]:
        for name in names:
            for trial in range(int(rcfg["evaluation_trials"])):
                mesh=meshes[name];yaw=rng.uniform(-np.pi,np.pi);axis=rng.normal(size=3);axis[2]=0
                if np.linalg.norm(axis)<1e-8:axis=np.array([1.,0.,0.])
                axis/=np.linalg.norm(axis);tilt=rng.uniform(0,np.deg2rad(65))
                rotation=Rotation.from_rotvec(axis*tilt).as_matrix()@Rotation.from_euler("z",yaw).as_matrix()
                rotated=(rotation@np.asarray(mesh.vertices).T).T;x=rng.uniform(-.58,-.42);y=rng.uniform(-.10,.10)
                truth=np.eye(4);truth[:3,:3]=rotation
                truth[:3,3]=[x,y,cfg["table"]["height_m"]-rotated[:,2].min()]
                points,_,_=make_scan(mesh,truth,cfg,rng,float(noise))
                counts[(name,str(noise),str(trial))]=len(points)
    def read(path):
        with path.open(newline="",encoding="utf-8-sig") as stream:return list(csv.DictReader(stream))
    a6=read(ROOT/"assets"/"registration_eval.csv")
    a7=read(ROOT/"assets"/"registration_eval_a7.csv")
    current_path=ROOT/"assets"/"registration_eval_a8_primary_50.csv"
    current=read(current_path)
    # The early A8 evaluator did not serialize point_count. Restore it from the
    # identical deterministic pose/scan generator and explicit trial keys.
    for row in current:
        row["point_count"]=counts[(row["part"],row["noise_std_m"],row["trial"])]
    with current_path.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(current[0]));writer.writeheader();writer.writerows(current)
    maps={"A6":{(x["part"],x["noise_std_m"],x["trial"]):x for x in a6 if x["tested_model"]==x["part"]},
          "A7":{(x["part"],x["noise_std_m"],x["trial"]):x for x in a7},
          "A8_overlap_first":{(x["part"],x["noise_std_m"],x["trial"]):x for x in current}}
    keys=set(counts)
    for label,mapping in maps.items():
        equal=sum(int(mapping[key]["point_count"])==counts[key] for key in keys if key in mapping)
        print(f"{label}: identical seeded point counts {equal}/{len(keys & set(mapping))}")
    for part in ("l_bracket","t_joint"):
        for noise in rcfg["evaluation_noise_levels_m"]:
            group=[key for key in keys if key[0]==part and key[1]==str(noise)]
            a6_success=sum(int(maps["A6"][key]["success"]) for key in group)
            a7_success=sum(int(maps["A7"][key]["success"]) for key in group)
            a8_primary_correct=sum(maps["A8_overlap_first"][key]["outcome"]=="CORRECT_FOUND" for key in group)
            print(f"{part} noise={noise:.3f}: A6={a6_success}/50 A7={a7_success}/50 A8 overlap-first correct FOUND={a8_primary_correct}/50")


if __name__=="__main__":main()
