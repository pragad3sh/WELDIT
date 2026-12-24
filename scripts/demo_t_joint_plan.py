"""Plan hand-authored T-joint and L-bracket fillets without the UI."""
from pathlib import Path
import sys
import argparse
import yaml
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from tests.test_sim_scene import four_part_scene
from weldit.core.path import SeamPath,SeamWaypoint
from weldit.sim.scene_builder import build_scene
from weldit.sim.planner import plan_seam_sequence

parser=argparse.ArgumentParser(); parser.add_argument("--unreachable",action="store_true"); args=parser.parse_args()
cfg=yaml.safe_load((ROOT/"config"/"weldit.yaml").read_text(encoding="utf-8"))
scene=four_part_scene()
# Keep all four parts as collision obstacles and locate the L bracket in a clear
# usable patch of the same table.
l_instance=scene.instances["l_bracket_0"]
l_instance.T_world_part=np.eye(4)
l_instance.T_world_part[:3,3]=[-.35,-.25,.75]
scene.workpieces[l_instance.workpiece_id].T_world_part=l_instance.T_world_part.tolist()
model=build_scene(scene)
if args.unreachable:
    seams=[(SeamPath("deliberately_unreachable",tuple(
        SeamWaypoint((3.0,y,3.0),(1,0,0),(0,0,1)) for y in (-.015,0,.015))))]
else:
    seams=[
        (SeamPath("t_joint_top_fillet",tuple(
            SeamWaypoint((.02,y,.02),(0,1,0),(1,0,0),(0,0,1)) for y in (-.015,0,.015)))),
        (SeamPath("l_bracket_root_fillet",tuple(
            SeamWaypoint((-.07,y,.02),(0,1,0),(1,0,0),(0,0,1)) for y in (-.015,0,.015)))),
    ]
seams_with_poses=[(seam,scene.instances["t_joint_1" if seam.id.startswith("t_joint") or args.unreachable else "l_bracket_0"].T_world_part) for seam in seams]
plan=plan_seam_sequence(model,seams_with_poses,cfg["weld"],cfg["planner"])
if not plan.success:
    failed=plan.seam_plans[-1]
    print(f"PLAN FAILED: seam index={plan.failed_seam}, waypoint={failed.failed_waypoint}: {plan.reason}; plan_time={failed.computation_time_s:.6f}s")
    raise SystemExit(0 if args.unreachable else 2)
for seam_plan in plan.seam_plans:
    print(f"PLAN OK: waypoints={len(seam_plan.waypoints)}, approach nodes={len(seam_plan.approach_path)}, retract nodes={len(seam_plan.retract_path)}, estimated weld time={seam_plan.travel_time_s:.2f}s")
    
    for wp in seam_plan.waypoints:
        print(f"  waypoint {wp.index}: tcp={tuple(round(float(v),4) for v in wp.p_world_tcp)}, roll={wp.roll_rad:.3f} rad, wire_tip_to_seam={wp.wire_tip_to_seam_m*1000:.3f} mm, contact_tip_to_work={wp.contact_tip_to_work_m*1000:.3f} mm, CTWD error={wp.ctwd_error_m*1000:.3f} mm, nozzle_clearance={wp.nozzle_clearance_m*1000:.3f} mm, position error={wp.position_error_m*1000:.3f} mm, angle residuals={np.rad2deg([wp.work_angle_error_rad,wp.travel_angle_error_rad]).round(3).tolist()} deg, contacts={len(wp.collisions)}, joint_margin={wp.joint_margin_rad:.3f} rad ({wp.joint_margin_fraction:.3f}), manipulability={wp.manipulability:.6g}, swept_samples={wp.swept_samples}")
if args.unreachable:
    print("Unreachable seam correctly rejected.")
else:
    print(f"Sequence OK: transitions={len(plan.transition_paths)}, transition swept samples={plan.transition_swept_samples}, estimated weld time={plan.estimated_weld_time_s:.2f}s")
    for index, seam_plan in enumerate(plan.seam_plans):
        duration = seam_plan.trajectory[-1]["time_s"] if seam_plan.trajectory else 0.0
        print(f"  seam {index}: plan_time={seam_plan.computation_time_s:.3f}s, swept_samples={seam_plan.swept_samples}, max_joint_jump={seam_plan.max_joint_jump_rad:.3f} rad, trajectory_samples={len(seam_plan.trajectory or [])}, trajectory_duration={duration:.2f}s, speed_error={seam_plan.trajectory_max_speed_error_fraction:.3%}, path_error={seam_plan.trajectory_max_path_error_m:.6f}m")



