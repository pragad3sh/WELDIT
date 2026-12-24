"""Run A3 planner measurements over long and relocated seams."""
from pathlib import Path
import sys,time
import numpy as np,yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from weldit.core.path import SeamPath,SeamWaypoint
from weldit.core.scene import Scene,PartDesign,PartInstance,SimulatedWorkpiece,mesh_hash
from weldit.sim.scene_builder import build_scene
from weldit.sim.planner import plan_seam
cfg=yaml.safe_load((ROOT/'config'/'weldit.yaml').read_text(encoding='utf-8'))
mesh_path=ROOT/'assets'/'parts'/'t_joint.stl';digest=mesh_hash(mesh_path.read_bytes())
design=PartDesign(digest,mesh_path.relative_to(ROOT).as_posix())

def scene_at(x,y):
 s=Scene();s.add_design(design);T=np.eye(4);T[:3,3]=[x,y,cfg['table']['height_m']];s.add_workpiece(SimulatedWorkpiece('physical_t0',digest,T.tolist()));inst=PartInstance('t0',digest,T.tolist(),'manual',None,'physical_t0');s.add_instance(inst);return s,inst

def report(label,result):
 if not result.success:
  print(f'{label}: FAIL reason={result.reason} failed_waypoint={result.failed_waypoint}',flush=True);return False
 wp=result.waypoints
 print(f'{label}: OK waypoints={len(wp)} work_err_deg={np.rad2deg(max(abs(w.work_angle_error_rad) for w in wp)):.3f} '
       f'travel_err_deg={np.rad2deg(max(abs(w.travel_angle_error_rad) for w in wp)):.3f} '
       f'standoff_err_mm={max(w.ctwd_error_m for w in wp)*1000:.3f} contacts={sum(len(w.collisions) for w in wp)} '
       f'swept={result.swept_samples} joint_margin_min_rad={min(w.joint_margin_rad for w in wp):.4f} '
       f'joint_margin_min_fraction={min(w.joint_margin_fraction for w in wp):.4f} manipulability_min={min(w.manipulability for w in wp):.6g} '
       f'max_joint_jump_rad={result.max_joint_jump_rad:.4f} plan_s={result.computation_time_s:.3f} '
       f'trajectory_duration_s={result.trajectory[-1]["time_s"]:.3f} samples={len(result.trajectory)} '
       f'speed_error={result.trajectory_max_speed_error_fraction:.3%} path_error_mm={result.trajectory_max_path_error_m*1000:.3f}',flush=True)
 return True

# 15-waypoint fillet seam spanning the full T-joint root line.
s,inst=scene_at(-.50,0);model=build_scene(s)
seam=SeamPath('long_top_edge',tuple(SeamWaypoint((.02,y,.02),(0,1,0),(1,0,0),(0,0,1)) for y in np.linspace(-.018,.018,15)),joint_type='fillet_t')
long_result=plan_seam(model,seam,inst.T_world_part,cfg['weld'],cfg['planner']);report('15-point seam',long_result)
# Same short T fillet at three different instance translations inside the configured zone.
for index,(x,y) in enumerate([(-.66,-.10),(-.51,0),(-.36,.10)]):
 s,inst=scene_at(x-.02,y);model=build_scene(s)
 short=SeamPath(f't_fillet_{index}',tuple(SeamWaypoint((.02,v,.02),(0,1,0),(1,0,0),(0,0,1)) for v in (-.015,0,.015)))
 result=plan_seam(model,short,inst.T_world_part,cfg['weld'],cfg['planner']);report(f'zone pose {index+1} center=({x:.2f},{y:.2f})',result)

