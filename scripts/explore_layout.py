"""Sweep UR10e workcell layouts against a weld-realistic fillet pose set."""
from __future__ import annotations
from pathlib import Path
import copy, itertools, sys, tempfile, time
import numpy as np
import yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from weldit.core.scene import Scene
from weldit.core.torch_frames import torch_rotation_part_tcp
from weldit.sim.scene_builder import build_scene
from weldit.sim.kinematics import solve_ik, collision_report
from weldit.sim.planner import _limits_ok

cfg = yaml.safe_load((ROOT / "config" / "weldit.yaml").read_text(encoding="utf-8"))
rolls = np.deg2rad(cfg["planner"]["roll_samples_deg"])
work = np.deg2rad(cfg["planner"]["work_angle_samples_deg"])
travel = np.deg2rad(cfg["planner"]["travel_angle_samples_deg"])
# The 40 x 30 cm target is sampled on a 10 cm lattice. Coordinates are world/table frame.
xs = np.linspace(-0.70, -0.30, 5)
ys = np.linspace(-0.15, 0.15, 4)
# T-joint fillet bisector: average of perpendicular adjoining-face outward normals.
n_a = np.array([1., 0., 0.]); n_b = np.array([0., 0., 1.])
bisector = (n_a + n_b) / np.linalg.norm(n_a + n_b)
tangent = np.array([0., 1., 0.])
layouts = list(itertools.product([.38, .50], [-.20, 0., .20], [.10, .45, .90]))


def largest_rect(mask: np.ndarray, xs: np.ndarray, ys: np.ndarray):
    best = (0, 0, 0, 0, 0, 0.)
    nr, nc = mask.shape
    for r0 in range(nr):
        for r1 in range(r0, nr):
            for c0 in range(nc):
                for c1 in range(c0, nc):
                    area = (r1-r0+1)*(c1-c0+1)
                    fraction = float(mask[r0:r1+1, c0:c1+1].mean())
                    if fraction >= .90 and area > best[0]:
                        best = (area, r0, r1, c0, c1, fraction)
    area, r0, r1, c0, c1, fraction = best
    if area == 0: return (0., 0., 0.)
    return (float(xs[c1]-xs[c0])*100, float(ys[r1]-ys[r0])*100, fraction)


results = []
pose_set = [(wa, ta, roll) for wa in work for ta in travel for roll in rolls]
with tempfile.TemporaryDirectory(dir=ROOT) as td:
    for bx, by, bz in layouts:
        c = copy.deepcopy(cfg)
        c["robot"]["base_pose_world"] = [bx, by, bz]
        c["robot"]["stand_height_m"] = bz
        path = Path(td) / "cfg.yaml"
        path.write_text(yaml.safe_dump(c), encoding="utf-8")
        model = build_scene(Scene(), path)
        fractions = np.zeros((len(ys), len(xs)), float)
        pose_ok = pose_n = 0
        seed_prev = np.array(c["planner"]["ik_seeds_rad"][0], float)
        seeds = [np.array(s, float) for s in c["planner"]["ik_seeds_rad"]]
        started = time.perf_counter()
        for iy, y in enumerate(ys):
            for ix, x in enumerate(xs):
                point_ok = 0
                p_surface = np.array([x, y, c["table"]["height_m"]])
                for wa, ta, roll in pose_set:
                    pose_n += 1
                    R = torch_rotation_part_tcp(tangent, bisector, wa, ta, roll)
                    p_tcp = p_surface - c["weld"]["arc_length_m"] * R[:, 2]
                    q = solve_ik(model, p_tcp, R, seed=seed_prev, tol=c["planner"]["position_tolerance_m"])
                    if q is None or not _limits_ok(model, q):
                        for seed in seeds[1:]:
                            q = solve_ik(model, p_tcp, R, seed=seed, tol=c["planner"]["position_tolerance_m"])
                            if q is not None and _limits_ok(model, q): break
                        else: q = None
                    if q is not None and not collision_report(model, q):
                        point_ok += 1; pose_ok += 1; seed_prev = q
                fractions[iy, ix] = point_ok / len(pose_set)
        elapsed = time.perf_counter() - started
        usable = fractions >= .90
        rect = largest_rect(usable, xs, ys)
        row = {"base": [bx, by, bz], "reachable_fraction": float(usable.mean()), "rectangle_cm": rect[:2],
               "rectangle_reachable_fraction": rect[2], "pose_successes": pose_ok, "pose_trials": pose_n,
               "grid_pose_fraction_min": float(fractions.min()), "grid_pose_fraction_max": float(fractions.max()),
               "elapsed_s": elapsed}
        results.append(row)
        print(f"base=({bx:.2f},{by:.2f},{bz:.2f}) points_ge90={usable.sum()}/{usable.size} "
              f"fraction={usable.mean():.3f} rect={rect[0]:.0f}x{rect[1]:.0f}cm rect_coverage={rect[2]:.3f} "
              f"poses={pose_ok}/{pose_n} elapsed={elapsed:.1f}s", flush=True)
best = max(results, key=lambda r: (r["rectangle_cm"][0]*r["rectangle_cm"][1],
                                  r["rectangle_reachable_fraction"],r["reachable_fraction"],
                                  r["base"][0],-abs(r["base"][1]),-r["base"][2]))
print("BEST", yaml.safe_dump(best, sort_keys=False), flush=True)
