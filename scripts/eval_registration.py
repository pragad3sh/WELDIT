"""Evaluate registration pose errors and wrong-model rejection under scan noise."""
from __future__ import annotations
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import trimesh
import yaml
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from weldit.core.registration import match_all_designs, render_expected_depth


def camera_basis(cfg):
    camera = np.asarray(cfg["camera"]["position_world_m"], float)
    target = np.asarray(cfg["camera"]["target_world_m"], float)
    z_axis = (camera - target) / np.linalg.norm(camera - target)
    x_axis = np.cross(np.array([0., 0., 1.]), z_axis)
    x_axis /= np.linalg.norm(x_axis)
    return camera, np.column_stack((x_axis, np.cross(z_axis, x_axis), z_axis))


def make_scan(mesh, pose, cfg, rng, noise_std):
    """Make a camera-facing sampled surface cloud with a pixel z-buffer."""
    points_part, face_ids = trimesh.sample.sample_surface(mesh, 30000, seed=int(rng.integers(2**31)))
    normals_part = np.asarray(mesh.face_normals)[face_ids]
    rotation = pose[:3, :3]
    points_world = (rotation @ points_part.T).T + pose[:3, 3]
    normals_world = (rotation @ normals_part.T).T
    camera, R_world_camera = camera_basis(cfg)
    facing = np.einsum("ij,ij->i", normals_world, camera - points_world) > 0
    p_camera = (points_world - camera) @ R_world_camera
    depth = -p_camera[:, 2]
    width, height = cfg["camera"]["resolution"]
    fovy = np.deg2rad(cfg["camera"]["fovy_deg"])
    fy = height / (2 * np.tan(fovy / 2))
    fx = fy
    u = np.rint((width - 1) / 2 + fx * p_camera[:, 0] / np.maximum(depth, 1e-9)).astype(int)
    v = np.rint((height - 1) / 2 - fy * p_camera[:, 1] / np.maximum(depth, 1e-9)).astype(int)
    valid = facing & (depth > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    ids = np.flatnonzero(valid)
    if not len(ids):
        return np.empty((0, 3)), camera, R_world_camera
    pixel = v[ids] * width + u[ids]
    order = np.argsort(depth[ids])
    _, first = np.unique(pixel[order], return_index=True)
    visible = ids[order[first]]
    points = points_world[visible]
    distance = np.linalg.norm(points - camera, axis=1)
    sigma = float(noise_std) + float(cfg["camera"].get("noise_distance_factor", .001)) * distance
    points += rng.normal(0, sigma[:, None], points.shape)
    keep = rng.random(len(points)) >= float(cfg["camera"].get("dropout_probability", .01))
    return points[keep], camera, R_world_camera


def symmetry_transforms(part_name):
    """Exact rigid symmetries in each fixture's part frame, about its origin."""
    identity = np.eye(4)
    if part_name == "t_joint":
        angles = (0, 180)
        flips = (False,)
    elif part_name == "l_bracket":
        angles = (0,)
        flips = (False,)
    elif part_name == "box_hole":
        # The square, centered through-hole box is invariant under the D4
        # rotations about its hole axis, including proper 180-degree flips
        # that reverse that axis.
        angles = (0, 90, 180, 270)
        flips = (False, True)
    else:
        raise KeyError(part_name)
    transforms = []
    for flip in flips:
        Rx = np.eye(3)
        if flip:
            Rx = Rotation.from_euler("x", 180, degrees=True).as_matrix()
        for degrees in angles:
            S = np.eye(4)
            S[:3, :3] = Rotation.from_euler("z", degrees, degrees=True).as_matrix() @ Rx
            transforms.append(S)
    return transforms


def pose_error(candidate, truth, part_name, position_scale_m=0.005,
               rotation_scale_deg=5.0):
    # Compare the returned primary pose only, modulo exact shape-preserving
    # transforms. Other ICP basins remain manual pose alternatives, not success.
    candidate = np.asarray(candidate, dtype=float)
    errors = []
    for symmetry_index, local in enumerate(symmetry_transforms(part_name)):
        equivalent = truth @ local
        delta = candidate[:3, :3] @ equivalent[:3, :3].T
        angle = float(np.rad2deg(np.arccos(np.clip((np.trace(delta) - 1) / 2, -1, 1))))
        position = float(np.linalg.norm(candidate[:3, 3] - equivalent[:3, 3]))
        errors.append((position, angle, symmetry_index != 0))
    return min(errors, key=lambda item: item[0] / max(position_scale_m, 1e-9) +
               item[1] / max(rotation_scale_deg, 1e-9))


def _margin_decision(candidates, margin):
    ordered=sorted(candidates,key=lambda item:(-float(item["score"]),item["design_id"]))
    if not ordered: return "NOT_FOUND",None,0.
    gap=float(ordered[0]["score"])-(float(ordered[1]["score"]) if len(ordered)>1 else 0.)
    if gap<float(margin): return "AMBIGUOUS",None,gap
    return "FOUND",ordered[0]["design_id"],gap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--output", type=Path, default=ROOT / "assets" / "registration_eval_a7.csv")
    parser.add_argument("--margin-output", type=Path, default=ROOT / "assets" / "registration_margin_curve.csv")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / "config" / "weldit.yaml").read_text(encoding="utf-8"))
    rcfg = dict(cfg["registration"])
    trials = args.trials or int(rcfg["evaluation_trials"])
    names = ("t_joint", "l_bracket", "box_hole")
    meshes = {n: trimesh.load(ROOT / "assets" / "parts" / f"{n}.stl", force="mesh")
              for n in (*names, "notched_boss_plate")}
    rng = np.random.default_rng(int(rcfg["random_seed"]))
    rows = []
    for noise in rcfg["evaluation_noise_levels_m"]:
        for name in names:
            for trial in range(trials):
                mesh = meshes[name]
                yaw = rng.uniform(-np.pi, np.pi)
                axis = rng.normal(size=3)
                axis[2] = 0
                if np.linalg.norm(axis) < 1e-8:
                    axis = np.array([1., 0., 0.])
                axis /= np.linalg.norm(axis)
                tilt = rng.uniform(0, np.deg2rad(65))
                rotation = (Rotation.from_rotvec(axis * tilt).as_matrix()
                            @ Rotation.from_euler("z", yaw).as_matrix())
                rotated = (rotation @ np.asarray(mesh.vertices).T).T
                x = rng.uniform(-.58, -.42)
                y = rng.uniform(-.10, .10)
                truth = np.eye(4)
                truth[:3, :3] = rotation
                truth[:3, 3] = [x, y, cfg["table"]["height_m"] - rotated[:, 2].min()]
                points, camera, R_world_camera = make_scan(mesh, truth, cfg, rng, float(noise))
                match_cfg = dict(rcfg, camera_position_world_m=camera,
                                 camera_rotation_world=R_world_camera,
                                 camera_fovy_deg=cfg["camera"]["fovy_deg"],
                                 camera_resolution=cfg["camera"]["resolution"])
                # MuJoCo depth is an un-noised z-buffer; XYZ scan points carry
                # the configured sensor noise and dropout, like capture_rgbd.
                match_cfg["depth_image"]=render_expected_depth(mesh,truth,match_cfg)
                started=time.perf_counter()
                matches=match_all_designs(meshes,points,cfg["table"]["height_m"],match_cfg)
                elapsed=time.perf_counter()-started
                match=max(matches,key=lambda item:item.candidates[0].score if item.candidates else 0.)
                candidate_rows=[]
                for candidate in match.candidates:
                    entry={"design_id":candidate.design_id,"score":candidate.score,
                           "missing_visible_surface_fraction":candidate.registration.missing_visible_surface_fraction,
                           "scan_empty_space_fraction":candidate.registration.scan_empty_space_fraction,
                           "position_error_m":None,"rotation_error_deg":None,
                           "symmetric_flip":False,"pose_hypothesis_index":None}
                    if candidate.design_id==name and candidate.registration.T_world_part is not None:
                        pos_error,rot_error,flip=pose_error(candidate.registration.T_world_part,truth,name,
                            float(rcfg["evaluation_position_tolerance_m"]),
                            float(rcfg["evaluation_rotation_tolerance_deg"]))
                        entry.update(position_error_m=pos_error,rotation_error_deg=rot_error,symmetric_flip=flip)
                    candidate_rows.append(entry)
                correct=[item for item in candidate_rows if item["design_id"]==name]
                correct_pose=correct[0] if correct else None
                pos_error=correct_pose["position_error_m"] if correct_pose else float("nan")
                rot_error=correct_pose["rotation_error_deg"] if correct_pose else float("nan")
                selected=match.design_id if match.status=="FOUND" else ""
                success=(match.status=="FOUND" and selected==name and correct_pose is not None
                         and pos_error<=rcfg["evaluation_position_tolerance_m"]
                         and rot_error<=rcfg["evaluation_rotation_tolerance_deg"])
                rows.append({"part":name,"noise_std_m":noise,"trial":trial,
                    "point_count":len(points),"status":match.status,"selected_design":selected,
                    "score_margin":match.score_margin,"candidate_count":len(candidate_rows),
                    "correct_candidate_found":int(correct_pose is not None),
                    "position_error_m":pos_error,"rotation_error_deg":rot_error,
                    "symmetric_flip":int(bool(correct_pose and correct_pose["symmetric_flip"])),
                    "success":int(success),"false_accept":int(match.status=="FOUND" and selected!=name),
                    "time_s":elapsed,"candidate_scores_json":json.dumps(candidate_rows,separators=(",",":"))})
                if (trial + 1) % 5 == 0:
                    print(f"{name} noise={noise:.3f} trial={trial + 1}/{trials}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"CSV: {args.output} rows={len(rows)}")
    for name in names:
        for noise in rcfg["evaluation_noise_levels_m"]:
            group=[r for r in rows if r["part"]==name and r["noise_std_m"]==noise]
            pose_rows=[r for r in group if r["correct_candidate_found"]]
            positions=np.asarray([float(r["position_error_m"])*1000 for r in pose_rows])
            rotations=np.asarray([float(r["rotation_error_deg"]) for r in pose_rows])
            print(f"{name} noise={noise:.3f} success={sum(r['success'] for r in group)}/{len(group)} "
                  f"false_accept={sum(r['false_accept'] for r in group)}/{len(group)} "
                  f"ambiguous={sum(r['status']=='AMBIGUOUS' for r in group)}/{len(group)} "
                  f"symmetric_flips={sum(r['symmetric_flip'] for r in group)} "
                  f"pos_med_p95_mm={np.median(positions):.3f}/{np.percentile(positions,95):.3f} "
                  f"rot_med_p95_deg={np.median(rotations):.3f}/{np.percentile(rotations,95):.3f} "
                  f"median_match_s={np.median([r['time_s'] for r in group]):.3f}",flush=True)

    # Re-score the recorded candidate ranks at each configured margin so the
    # false-accept/success tradeoff is visible without changing fit thresholds.
    curve=[]
    margin_values=rcfg.get("evaluation_margin_values",[0.,.025,.05,.075,.1,.15,.2,.3,.4])
    for margin in margin_values:
        for noise in rcfg["evaluation_noise_levels_m"]:
            group=[r for r in rows if r["noise_std_m"]==noise]
            success=wrong=ambiguous=not_found=0
            for row in group:
                candidates=json.loads(row["candidate_scores_json"])
                status,selected,gap=_margin_decision(candidates,float(margin))
                if status=="AMBIGUOUS": ambiguous+=1
                elif status=="NOT_FOUND": not_found+=1
                elif selected!=row["part"]: wrong+=1
                else:
                    correct=next((item for item in candidates if item["design_id"]==row["part"]),None)
                    if correct and correct["position_error_m"] is not None and \
                       correct["position_error_m"]<=rcfg["evaluation_position_tolerance_m"] and \
                       correct["rotation_error_deg"]<=rcfg["evaluation_rotation_tolerance_deg"]:
                        success+=1
            curve.append({"margin":float(margin),"noise_std_m":float(noise),
                          "correct_success":success,"false_accepts":wrong,
                          "ambiguous":ambiguous,"not_found":not_found,"scans":len(group)})
            print(f"margin={float(margin):.3f} noise={noise:.3f} success={success}/{len(group)} "
                  f"false_accepts={wrong}/{len(group)} ambiguous={ambiguous} not_found={not_found}",flush=True)
    args.margin_output.parent.mkdir(parents=True,exist_ok=True)
    with args.margin_output.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(curve[0]));writer.writeheader();writer.writerows(curve)
    print(f"Margin curve CSV: {args.margin_output} rows={len(curve)}")


if __name__ == "__main__":
    main()
