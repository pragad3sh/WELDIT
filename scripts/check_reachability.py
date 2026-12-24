"""Validate 100 random weld torch poses in the configured usable zone."""
from pathlib import Path
import sys
import numpy as np
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from weldit.core.scene import Scene
from weldit.core.torch_frames import torch_rotation_part_tcp
from weldit.sim.scene_builder import build_scene
from weldit.sim.kinematics import solve_ik,collision_report
from weldit.sim.planner import _limits_ok
cfg=yaml.safe_load((ROOT/'config'/'weldit.yaml').read_text(encoding='utf-8'))
model=build_scene(Scene()); rng=np.random.default_rng(17)
zone=cfg['table']['usable_zone_world_m']; n_a=np.array([1.,0.,0.]); n_b=np.array([0.,0.,1.]); n=(n_a+n_b)/np.linalg.norm(n_a+n_b); tangent=np.array([0.,1.,0.])
angles=[(np.deg2rad(w),np.deg2rad(t),np.deg2rad(r)) for w in cfg['planner']['work_angle_samples_deg'] for t in cfg['planner']['travel_angle_samples_deg'] for r in cfg['planner']['roll_samples_deg']]
seeds=[np.array(s,float) for s in cfg['planner']['ik_seeds_rad']]
seed=seeds[0]; success=0; failures=[]; orientations=[]
for i in range(100):
    p_surface=np.array([rng.uniform(*zone[a]) for a in ('x','y','z')])
    wa,ta,roll=angles[int(rng.integers(len(angles)))]; R=torch_rotation_part_tcp(tangent,n,wa,ta,roll)
    p_tcp=p_surface-cfg['weld']['arc_length_m']*R[:,2]
    candidates=[seed]+seeds
    q=None
    for s in candidates:
        q=solve_ik(model,p_tcp,R,seed=s,tol=cfg['planner']['position_tolerance_m'])
        if q is not None and _limits_ok(model,q) and not collision_report(model,q): break
        q=None
    if q is not None: success+=1; seed=q; orientations.append((wa,ta,roll))
    else: failures.append((i,p_surface.tolist(),float(wa),float(ta),float(roll)))
print(f'Usable zone surface targets: x={zone["x"]}, y={zone["y"]}, z={zone["z"]} m; XY area={(zone["x"][1]-zone["x"][0])*(zone["y"][1]-zone["y"][0]):.3f} m^2')
print(f'Random torch poses passing IK, joint limits and collision checks: {success}/100')
print(f'Configured orientation set: {len(angles)}; failures: {failures}')
