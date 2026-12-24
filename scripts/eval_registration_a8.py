"""Evaluate safe pose ambiguity outcomes on seeded registration scans."""
from __future__ import annotations
import argparse,csv,json,sys,time
from pathlib import Path
import numpy as np
import trimesh,yaml
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.eval_registration import make_scan,pose_error,symmetry_transforms
from weldit.core.registration import match_all_designs,render_expected_depth,_poses_ambiguous


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--trials",type=int,default=10)
    parser.add_argument("--view",choices=("primary","second"),default="primary")
    parser.add_argument("--parts",nargs="+",choices=("t_joint","l_bracket","box_hole"),
                        default=("t_joint","l_bracket","box_hole"))
    parser.add_argument("--output",type=Path,default=ROOT/"assets"/"registration_eval_a8.csv")
    args=parser.parse_args()
    cfg=yaml.safe_load((ROOT/"config"/"weldit.yaml").read_text(encoding="utf-8"));rcfg=dict(cfg["registration"])
    scan_cfg=dict(cfg)
    if args.view=="second":
        scan_cfg["camera"]={**cfg["camera"],**cfg["camera"]["second_view"]}
    names=tuple(args.parts)
    all_design_names=("t_joint","l_bracket","box_hole","notched_boss_plate")
    meshes={name:trimesh.load(ROOT/"assets"/"parts"/f"{name}.stl",force="mesh") for name in all_design_names}
    rows=[]
    for noise_index,noise in enumerate(rcfg["evaluation_noise_levels_m"]):
        for part_index,name in enumerate(names):
            for trial in range(args.trials):
                # Separate deterministic streams per sample: primary and second
                # views then see identical poses even when their pixel counts differ.
                trial_seed=int(rcfg["random_seed"])+noise_index*1_000_000+part_index*10_000+trial*100
                pose_rng=np.random.default_rng(trial_seed)
                mesh=meshes[name];yaw=pose_rng.uniform(-np.pi,np.pi);axis=pose_rng.normal(size=3);axis[2]=0
                if np.linalg.norm(axis)<1e-8:axis=np.array([1.,0.,0.])
                axis/=np.linalg.norm(axis);tilt=pose_rng.uniform(0,np.deg2rad(65))
                R=(Rotation.from_rotvec(axis*tilt).as_matrix()@Rotation.from_euler("z",yaw).as_matrix())
                rotated=(R@np.asarray(mesh.vertices).T).T;x=pose_rng.uniform(-.58,-.42);y=pose_rng.uniform(-.10,.10)
                T_world_part=np.eye(4);T_world_part[:3,:3]=R
                T_world_part[:3,3]=[x,y,cfg["table"]["height_m"]-rotated[:,2].min()]
                scan_started=time.perf_counter()
                points,camera,R_world_camera=make_scan(mesh,T_world_part,scan_cfg,
                    np.random.default_rng(trial_seed+1),float(noise))
                camera_cfg=dict(rcfg,camera_position_world_m=camera,camera_rotation_world=R_world_camera,
                    camera_fovy_deg=scan_cfg["camera"]["fovy_deg"],camera_resolution=scan_cfg["camera"]["resolution"])
                camera_cfg["depth_image"]=render_expected_depth(mesh,T_world_part,camera_cfg)
                started=time.perf_counter();matches=match_all_designs(meshes,points,cfg["table"]["height_m"],camera_cfg)
                elapsed=time.perf_counter()-started;total_elapsed=time.perf_counter()-scan_started;match=matches[0]
                selected=match.design_id or "";position_error=rotation_error=float("nan");flip=0
                if selected==name and match.registration is not None and match.registration.T_world_part is not None:
                    position_error,rotation_error,flipped=pose_error(match.registration.T_world_part,T_world_part,name,
                        rcfg["evaluation_position_tolerance_m"],rcfg["evaluation_rotation_tolerance_deg"])
                    flip=int(flipped)
                pose_correct=(selected==name and position_error<=rcfg["evaluation_position_tolerance_m"] and
                              rotation_error<=rcfg["evaluation_rotation_tolerance_deg"])
                status=match.status
                outcome=("CORRECT_FOUND" if status=="FOUND" and pose_correct else
                         "WRONG_FOUND" if status=="FOUND" else
                         "NOT_FOUND" if status=="NOT_FOUND" else status)
                reg=match.registration
                design_details=[]
                for candidate in match.candidates:
                    candidate_reg=candidate.registration
                    hypotheses=candidate_reg.candidate_poses or ([candidate_reg.T_world_part] if candidate_reg.T_world_part is not None else [])
                    errors=[]
                    if candidate.design_id==name:
                        errors=[pose_error(pose,T_world_part,name,rcfg["evaluation_position_tolerance_m"],
                            rcfg["evaluation_rotation_tolerance_deg"])[:2] for pose in hypotheses]
                    design_details.append({"design_id":candidate.design_id,"score":candidate.score,
                        "poses":[pose.tolist() for pose in hypotheses],"pose_scores":candidate_reg.candidate_pose_scores,
                        "missing_fractions":candidate_reg.candidate_pose_missing_fractions,
                        "empty_fractions":candidate_reg.candidate_pose_empty_fractions,
                        "errors":errors})
                rows.append({"view":args.view,"part":name,"noise_std_m":noise,"trial":trial,"status":status,"outcome":outcome,
                    "selected_design":selected,"position_error_m":position_error,"rotation_error_deg":rotation_error,
                    "symmetric_flip":flip,"candidate_poses":len(reg.candidate_poses) if reg else 0,
                    "candidate_scores":json.dumps(reg.candidate_pose_scores if reg else []),
                    "candidate_missing":json.dumps(reg.candidate_pose_missing_fractions if reg else []),
                    "candidate_empty":json.dumps(reg.candidate_pose_empty_fractions if reg else []),
                    "design_details":json.dumps(design_details,separators=(",",":")),
                    "time_s":elapsed,"total_time_s":total_elapsed})
                if (trial+1)%5==0:print(f"{name} noise={noise:.3f} {trial+1}/{args.trials}",flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    for part in names:
        for noise in rcfg["evaluation_noise_levels_m"]:
            group=[r for r in rows if r["part"]==part and float(r["noise_std_m"])==float(noise)]
            counts={key:sum(r["outcome"]==key for r in group) for key in ("CORRECT_FOUND","WRONG_FOUND","AMBIGUOUS_POSE","AMBIGUOUS","NOT_FOUND")}
            print(f"{part} noise={noise:.3f} {counts} median_s={np.median([r['time_s'] for r in group]):.3f}")
    curve=[]
    for margin in rcfg["pose_ambiguity_margin_values"]:
        for noise in rcfg["evaluation_noise_levels_m"]:
            group=[r for r in rows if float(r["noise_std_m"])==float(noise)]
            counts={key:0 for key in ("CORRECT_FOUND","WRONG_FOUND","AMBIGUOUS_POSE","AMBIGUOUS","NOT_FOUND")}
            for row in group:
                designs=sorted(json.loads(row["design_details"]),key=lambda item:(-item["score"],item["design_id"]))
                if not designs:counts["NOT_FOUND"]+=1;continue
                gap=designs[0]["score"]-(designs[1]["score"] if len(designs)>1 else 0.)
                if gap<rcfg["design_score_margin"]:counts["AMBIGUOUS"]+=1;continue
                top=designs[0]
                if top["design_id"]!=row["part"]:counts["WRONG_FOUND"]+=1;continue
                poses=[np.asarray(pose,float) for pose in top["poses"]]
                scores=top["pose_scores"]
                if _poses_ambiguous(poses,scores,{**rcfg,"pose_score_margin":float(margin)},
                        symmetry_transforms(row["part"])):counts["AMBIGUOUS_POSE"]+=1;continue
                if not top["errors"]:counts["NOT_FOUND"]+=1;continue
                p_err,r_err=top["errors"][0]
                key=("CORRECT_FOUND" if p_err<=rcfg["evaluation_position_tolerance_m"] and
                    r_err<=rcfg["evaluation_rotation_tolerance_deg"] else "WRONG_FOUND")
                counts[key]+=1
            curve.append({"view":args.view,"pose_margin":margin,"noise_std_m":noise,**counts,"scans":len(group)})
            print(f"view={args.view} pose_margin={margin:.3f} noise={noise:.3f} {counts}")
    curve_path=ROOT/"assets"/f"registration_pose_margin_a8_{args.view}.csv"
    with curve_path.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(curve[0]));writer.writeheader();writer.writerows(curve)
    print(f"margin CSV {curve_path}")
    print(f"CSV {args.output} rows={len(rows)}")


if __name__=="__main__":main()
