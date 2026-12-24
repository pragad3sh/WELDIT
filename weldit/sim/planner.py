"""MuJoCo-backed weld seam pose search and motion validation."""
from __future__ import annotations
from dataclasses import dataclass,asdict
import time
from threading import Event
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation,Slerp
from weldit.core.torch_frames import torch_rotation_part_tcp
from .kinematics import solve_ik,tcp_pose,site_pose,collision_report


@dataclass
class PlannedWaypoint:
    index:int
    p_world_tcp:tuple[float,float,float]
    R_world_tcp:list
    q:tuple[float,...]
    roll_rad:float
    ctwd_error_m:float
    position_error_m:float
    work_angle_error_rad:float
    travel_angle_error_rad:float
    collisions:list
    wire_tip_to_seam_m:float=0.0
    contact_tip_to_work_m:float=0.0
    nozzle_clearance_m:float=float("inf")
    joint_margin_rad:float=0.0
    joint_margin_fraction:float=0.0
    manipulability:float=0.0
    swept_samples:int=0


@dataclass
class PlanResult:
    success:bool
    reason:str|None
    failed_waypoint:int|None
    waypoints:list[PlannedWaypoint]
    approach_q:tuple[float,...]|None=None
    retract_q:tuple[float,...]|None=None
    approach_path:list[tuple[float,...]]|None=None
    retract_path:list[tuple[float,...]]|None=None
    travel_time_s:float=0.0
    swept_samples:int=0
    computation_time_s:float=0.0
    trajectory:list|None=None
    trajectory_max_speed_error_fraction:float=0.0
    trajectory_max_path_error_m:float=0.0
    max_joint_jump_rad:float=0.0
    diagnostic_q:tuple[float,...]|None=None
    def as_dict(self):
        return {"success":self.success,"reason":self.reason,"failed_waypoint":self.failed_waypoint,
                "waypoints":[asdict(w) for w in self.waypoints],"approach_q":self.approach_q,
                "retract_q":self.retract_q,"approach_path":self.approach_path,
                "retract_path":self.retract_path,"travel_time_s":self.travel_time_s,
                "diagnostic_q":self.diagnostic_q}


@dataclass
class SequenceResult:
    success:bool
    reason:str|None
    failed_seam:int|None
    seam_plans:list[PlanResult]
    transition_paths:list[list[tuple[float,...]]]
    estimated_weld_time_s:float
    transition_swept_samples:list[int]=None


class _PlanningCancelled(Exception):
    pass


class _CollisionCache:
    """Per-plan exact-q cache for repeated collision probes at graph nodes."""
    def __init__(self,model):
        self.model=model
        self._results={}
        self.hits=0
        self.misses=0

    def __call__(self,q):
        values=np.asarray(q,dtype=np.float64).reshape(-1)
        key=tuple(values.tolist())
        if key in self._results:
            self.hits+=1
            return list(self._results[key])
        self.misses+=1
        result=tuple(collision_report(self.model,values))
        self._results[key]=result
        return list(result)


def _emit_progress(callback,phase,completed,total):
    if callback is not None:
        callback({"phase":phase,"completed":int(completed),"total":int(total)})


def _check_cancel(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise _PlanningCancelled


def _swept_check(model,q0,q1,max_step_rad,collision_fn=None,cancel_event=None):
    q0=np.asarray(q0,float);q1=np.asarray(q1,float)
    count=max(1,int(np.ceil(np.max(np.abs(q1-q0))/max_step_rad)))
    checked=count+1
    query=collision_fn or (lambda q:collision_report(model,q))
    for t in np.linspace(0,1,checked):
        _check_cancel(cancel_event)
        if query((1-t)*q0+t*q1): return False,checked
    return True,checked


def _edge_free(model,q0,q1,samples=None,max_step_rad=None,collision_fn=None,cancel_event=None):
    if max_step_rad is not None:
        return _swept_check(model,q0,q1,max_step_rad,collision_fn,cancel_event)[0]
    query=collision_fn or (lambda q:collision_report(model,q))
    for t in np.linspace(0,1,samples):
        _check_cancel(cancel_event)
        if query((1-t)*q0+t*q1): return False
    return True


def _joint_metrics(model,q):
    margins=[]; fractions=[]
    for jid in range(model.njnt):
        if model.jnt_limited[jid]:
            lo,hi=model.jnt_range[jid]; value=q[model.jnt_qposadr[jid]]
            margins.append(float(min(value-lo,hi-value)))
            fractions.append(float(min(value-lo,hi-value)/(hi-lo)))
    data=mujoco.MjData(model);data.qpos[:]=q;mujoco.mj_forward(model,data)
    sid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SITE,"tcp")
    jp=np.zeros((3,model.nv));jr=np.zeros((3,model.nv));mujoco.mj_jacSite(model,data,jp,jr,sid)
    J=np.vstack((jp,jr))[:,:6]
    sigma=np.linalg.svd(J,compute_uv=False)
    return min(margins,default=float("inf")),min(fractions,default=float("inf")),float(np.prod(sigma))


def _trajectory_sample_times(duration,dt):
    """Fixed dt samples with one final short interval, avoiding a tiny duplicate."""
    intervals=int(np.floor(float(duration)/float(dt)))
    times=np.arange(intervals+1,dtype=float)*float(dt)
    remainder=float(duration)-times[-1]
    if remainder>max(1e-12,float(dt)*1e-9):
        times=np.r_[times,float(duration)]
    else:
        times[-1]=float(duration)
    return times


def _timed_trajectory(model,points_tcp,rotations_tcp,q_seed,weld_cfg,planner_cfg,
                      collision_fn=None,cancel_event=None,progress_callback=None):
    speed=float(weld_cfg["speed_m_s"]);dt=float(planner_cfg["trajectory_dt_s"])
    lengths=np.linalg.norm(np.diff(points_tcp,axis=0),axis=1);cum=np.r_[0.,np.cumsum(lengths)];total=float(cum[-1])
    if total<=1e-9:return [],0.,0.
    duration=total/speed;times=_trajectory_sample_times(duration,dt)
    rotations=Rotation.from_matrix(np.asarray(rotations_tcp));samples=[];q_prev=np.asarray(q_seed,float)
    max_path=0.
    for sample_index,t in enumerate(times):
        _check_cancel(cancel_event)
        _emit_progress(progress_callback,"trajectory",sample_index,len(times))
        distance=min(speed*t,total);seg=min(int(np.searchsorted(cum,distance,side="right")-1),len(lengths)-1)
        u=0. if lengths[seg]<1e-12 else float(np.clip((distance-cum[seg])/lengths[seg],0.,1.))
        p=(1-u)*points_tcp[seg]+u*points_tcp[seg+1]
        orient=Slerp([0.,1.],Rotation.from_matrix([rotations_tcp[seg],rotations_tcp[seg+1]]))([u])[0].as_matrix()
        q=solve_ik(model,p,orient,seed=q_prev,
            max_iter=int(planner_cfg["ik_polish_max_iterations"]),
            tol=float(planner_cfg["ik_polish_position_tolerance_m"]),
            angle_tol=np.deg2rad(float(planner_cfg["ik_polish_angle_tolerance_deg"])))
        query=collision_fn or (lambda candidate:collision_report(model,candidate))
        if q is None or not _limits_ok(model,q) or query(q):
            raise RuntimeError(f"timed trajectory IK/collision failed at t={t:.3f}s")
        actual,_=tcp_pose(model,q);err=float(np.linalg.norm(actual-p));max_path=max(max_path,err)
        if err>planner_cfg["tcp_path_tolerance_m"]:raise RuntimeError(f"timed trajectory path error {err:.6f} m exceeds tolerance")
        samples.append({"time_s":float(t),"p_world_tcp":p.tolist(),"q":np.asarray(q).tolist()});q_prev=q
    speed_errors=[]
    for a,b in zip(samples,samples[1:]):
        ds=float(np.linalg.norm(np.asarray(b["p_world_tcp"])-np.asarray(a["p_world_tcp"])))
        actual_speed=ds/(b["time_s"]-a["time_s"])
        speed_errors.append(abs(actual_speed-speed)/speed)
    max_speed=max(speed_errors,default=0.)
    if max_speed>.05:raise RuntimeError(f"timed trajectory TCP speed error {max_speed:.3%} exceeds 5%")
    _emit_progress(progress_callback,"trajectory",len(times),len(times))
    return samples,max_speed,max_path


def _limits_ok(model,q):
    for jid in range(model.njnt):
        if model.jnt_limited[jid]:
            adr=model.jnt_qposadr[jid]
            if not model.jnt_range[jid,0] <= q[adr] <= model.jnt_range[jid,1]: return False
    return True


def _nozzle_clearance_m(model,q):
    """Minimum signed distance from the nozzle proxy to every part geom."""
    nozzle_id=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,"torch_nozzle_collision")
    if nozzle_id<0: return float("inf")
    data=mujoco.MjData(model); data.qpos[:]=q; mujoco.mj_forward(model,data)
    part_ids=[]
    for geom_id in range(model.ngeom):
        name=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,geom_id) or ""
        if ((name.startswith("workpiece_") or name.startswith("part_")) and
                not name.startswith(("workpiece_visual_","part_visual_"))):
            part_ids.append(geom_id)
    if not part_ids: return float("inf")
    fromto=np.zeros(6,dtype=np.float64)
    return min(float(mujoco.mj_geomDistance(model,data,nozzle_id,geom_id,1.0,fromto))
               for geom_id in part_ids)


def _contact_description(hit):
    point = hit.get("position_world")
    where = ("" if point is None else
             f" at ({point[0]:.3f}, {point[1]:.3f}, {point[2]:.3f}) m")
    depth_mm = max(0.0, -1000.0 * float(hit.get("distance_m", 0.0)))
    return f"{hit['geom1']} vs {hit['geom2']}{where}, penetration {depth_mm:.2f} mm"


def preview_seam_start(model, seam, T_world_part, weld, planner, angles_deg, seed, roll_rad=None, perpendicular_start=False, table_normal_world=(0.0, 0.0, 1.0)):
    """Yield after each unsuccessful IK attempt so Qt can process newer edits."""
    params = seam.effective_parameters(weld)
    point = seam.points_in_world(T_world_part)[0]
    tangent = seam.tangents_in_world(T_world_part)[0]
    normal = seam.normals_in_world(T_world_part)[0]
    if perpendicular_start:
        normal = np.asarray(table_normal_world, float).reshape(3)
        normal = normal / np.linalg.norm(normal)
    offset = Rotation.from_euler("xyz", angles_deg, degrees=True).as_matrix()
    rolls = [roll_rad] if roll_rad is not None else np.deg2rad(list(dict.fromkeys(
        planner.get("roll_coarse_samples_deg", []) + planner["roll_samples_deg"])))
    blocked = None
    for roll in rolls:
        work_angle = 0.0 if perpendicular_start else np.deg2rad(params["work_angle_deg"])
        travel_angle = 0.0 if perpendicular_start else np.deg2rad(params["travel_angle_deg"])
        rotation = offset @ torch_rotation_part_tcp(
            tangent, normal, work_angle, travel_angle, roll)
        target = point - params.get("arc_length_m", .002) * rotation[:, 2]
        for initial in (seed, np.zeros(model.nq), *planner["ik_seeds_rad"]):
            q = solve_ik(model, target, rotation, seed=initial,
                         tol=planner["ik_polish_position_tolerance_m"],
                         angle_tol=np.deg2rad(planner["ik_polish_angle_tolerance_deg"]))
            if q is not None and _limits_ok(model, q):
                hits = collision_report(model, q)
                if not hits:
                    return q, roll, ""
                blocked = hits[0]
            yield
    return None, None, (f"Start pose blocked ({_contact_description(blocked)})"
                        if blocked else "No in-limit IK solution at seam start")


def _candidate_layers(model,points,normals,tangents,work,travel_angle,rolls,seeds,arc_length,
                      position_tol,angle_tol,edge_samples,max_joint_step,planner_cfg,
                      collision_fn,cancel_event,progress_callback,orientation_offset,expanded=False):
    layers=[]; prev_q=None
    for i,(surface_p,n,tangent) in enumerate(zip(points,normals,tangents)):
        _check_cancel(cancel_event)
        layer=[]
        full_rolls=np.asarray(rolls,float)
        coarse_deg=planner_cfg.get("roll_coarse_samples_deg",planner_cfg["roll_samples_deg"])
        coarse_rolls=np.deg2rad(np.asarray(coarse_deg,float))
        refine_offsets=np.deg2rad(np.asarray(planner_cfg.get("roll_refine_offsets_deg",[]),float))
        seeds_for_fallback=seeds if prev_q is None else [prev_q,*seeds]
        if expanded:
            coarse_rolls = full_rolls
            if layers:
                seeds_for_fallback = [item[0] for item in layers[-1]] + seeds
        contacts = []
        rejected_limits = 0
        rejected_accuracy = 0

        def solve_roll(roll):
            nonlocal rejected_limits, rejected_accuracy
            _check_cancel(cancel_event)
            locked_rotation = planner_cfg.get("locked_rotation_world_tcp")
            R = (np.asarray(locked_rotation, float) if locked_rotation is not None else
                 orientation_offset @ torch_rotation_part_tcp(tangent,n,work,travel_angle,roll))
            p_tcp=surface_p-arc_length*R[:,2]
            for seed in seeds_for_fallback:
                _check_cancel(cancel_event)
                q=solve_ik(model,p_tcp,R,seed=seed,
                    tol=position_tol,angle_tol=angle_tol)
                if q is None:
                    continue
                if not _limits_ok(model,q):
                    rejected_limits += 1
                    continue
                q=solve_ik(model,p_tcp,R,seed=q,
                    max_iter=int(planner_cfg["ik_polish_max_iterations"]),
                    tol=float(planner_cfg["ik_polish_position_tolerance_m"]),
                    angle_tol=np.deg2rad(float(planner_cfg["ik_polish_angle_tolerance_deg"])))
                if q is None:
                    rejected_accuracy += 1
                    continue
                if not _limits_ok(model,q):
                    rejected_limits += 1
                    continue
                p_actual,R_actual=tcp_pose(model,q)
                pos_error=float(np.linalg.norm(p_actual-p_tcp))
                Rerr=R.T@R_actual
                angular_error=float(np.arccos(np.clip((np.trace(Rerr)-1)/2,-1,1)))
                if (pos_error > min(position_tol, float(planner_cfg["ik_polish_position_tolerance_m"]))
                        or angular_error > min(angle_tol, np.deg2rad(planner_cfg["ik_polish_angle_tolerance_deg"]))):
                    rejected_accuracy += 1
                    continue
                hits = collision_fn(q)
                if hits:
                    contacts.append((hits[0], tuple(float(value) for value in q)))
                    continue
                return (q,R,float(roll),pos_error)
            return None

        coarse=[]
        for roll in coarse_rolls:
            solved=solve_roll(float(roll))
            if solved is not None: coarse.append(solved)
        if not coarse:
            # The configured coarse set may miss a narrow wrist branch; retain
            # the full configured set as a bounded recovery pass.
            for roll in full_rolls:
                if any(abs(float(roll)-float(old))<1e-8 for old in coarse_rolls): continue
                solved=solve_roll(float(roll))
                if solved is not None: coarse.append(solved)
        if not coarse:
            _emit_progress(progress_callback,"ik",i+1,len(points))
            if contacts:
                reason = (f"All {len(contacts)} accurate IK attempts had contact. "
                          f"Example: {_contact_description(contacts[0][0])}")
            elif rejected_accuracy:
                reason = "IK could not meet pose tolerance"
            elif rejected_limits:
                reason = "IK solutions exceeded joint limits"
            else:
                reason = "IK did not converge for any sampled roll"
            return None, i, f"WP {i} - {reason}", contacts[0][1] if contacts else None
        coarse.sort(key=lambda item:np.linalg.norm(item[0]-prev_q) if prev_q is not None else np.linalg.norm(item[0]))
        best_roll=coarse[0][2]
        refine_rolls=[]
        for offset in refine_offsets:
            target=best_roll+float(offset)
            nearest=full_rolls[int(np.argmin(np.abs(full_rolls-target)))]
            if abs(float(nearest)-target)<=np.deg2rad(float(planner_cfg.get("roll_refine_snap_tolerance_deg",25.))):
                refine_rolls.append(float(nearest))
        layer.extend(coarse)
        for roll in refine_rolls:
            if any(abs(float(roll)-item[2])<1e-8 for item in layer): continue
            solved=solve_roll(roll)
            if solved is not None: layer.append(solved)
        layer.sort(key=lambda item:np.linalg.norm(item[0]-prev_q) if prev_q is not None else np.linalg.norm(item[0]))
        _emit_progress(progress_callback,"ik",i+1,len(points))
        layers.append(layer)
        # Warm-start the next waypoint from the closest feasible orientation.
        prev_q=layer[0][0]
    # Layered graph search: edge only if dense joint interpolation is collision-free.
    costs=[np.zeros(len(layers[0]))]; back=[]
    for k in range(1,len(layers)):
        _check_cancel(cancel_event)
        edge_contacts = []
        def edge_query(q):
            hits = collision_fn(q)
            if hits and not edge_contacts:
                edge_contacts.append((hits[0], tuple(float(value) for value in q)))
            return hits
        new=np.full(len(layers[k]),np.inf); parents=np.full(len(layers[k]),-1,int)
        for j,(q1,*_) in enumerate(layers[k]):
            for i,(q0,*__) in enumerate(layers[k-1]):
                _check_cancel(cancel_event)
                if not np.isfinite(costs[-1][i]) or not _edge_free(
                        model,q0,q1,max_step_rad=max_joint_step,
                        collision_fn=edge_query,cancel_event=cancel_event): continue
                value=costs[-1][i]+np.linalg.norm(q1-q0)
                if value<new[j]: new[j]=value; parents[j]=i
        costs.append(new); back.append(parents)
        _emit_progress(progress_callback,"graph",k,len(layers)-1)
        if not np.isfinite(new).any():
            return (None, k, (f"WP {k-1} to {k} - contact during motion. "
                              f"Example: {_contact_description(edge_contacts[0][0])}"),
                    edge_contacts[0][1] if edge_contacts else None)
    index=int(np.argmin(costs[-1])); choices=[index]
    for parents in reversed(back): choices.append(int(parents[choices[-1]]))
    choices.reverse()
    return [layer[j] for layer,j in zip(layers,choices)],None,None,None


def _plan_seam_impl(model,seam,T_world_part,weld_config,planner_config,
                    collision_cache=None,progress_callback=None,cancel_event=None,
                    orientation_offset_rpy_deg=(0.0,0.0,0.0)):
    """Plan a hand-authored SeamPath; returns an explicit first-failure report."""
    plan_started=time.perf_counter()
    def failed(reason,failed_waypoint=None,diagnostic_q=None):
        return PlanResult(False,reason,failed_waypoint,[],
                          computation_time_s=time.perf_counter()-plan_started,
                          diagnostic_q=diagnostic_q)
    collision_fn=collision_cache or _CollisionCache(model)
    _check_cancel(cancel_event)
    points=seam.points_in_world(T_world_part)
    normals=seam.normals_in_world(T_world_part)
    tangents=seam.tangents_in_world(T_world_part)
    rolls=np.deg2rad(planner_config["roll_samples_deg"])
    orientation_offset=Rotation.from_euler("xyz",orientation_offset_rpy_deg,degrees=True).as_matrix()
    weld_config=seam.effective_parameters(weld_config)
    if not seam.enabled:
        return failed("seam is disabled")
    arc_length=float(weld_config.get("arc_length_m",0.002))
    arc_range=weld_config.get("arc_length_range_m",[0.0,0.003])
    if not float(arc_range[0])<=arc_length<=float(arc_range[1]):
        return failed("arc length is outside the configured range")
    expected_ctwd=float(weld_config["ctwd_m"])
    wire_stickout=float(weld_config["wire_stickout_m"])
    if abs(expected_ctwd-(arc_length+wire_stickout))>0.0005:
        return failed("CTWD must equal arc length plus the configured wire stickout")
    seeds=[np.zeros(model.nq)]+[np.asarray(s,float) for s in planner_config["ik_seeds_rad"]]
    if "initial_q" in planner_config:
        seeds.insert(0, np.asarray(planner_config["initial_q"], float))
    _emit_progress(progress_callback,"ik",0,len(points))
    search_args=(model,points,normals,tangents,np.deg2rad(weld_config["work_angle_deg"]),
        np.deg2rad(weld_config["travel_angle_deg"]),rolls,seeds,arc_length,
        planner_config["position_tolerance_m"],np.deg2rad(planner_config["angle_tolerance_deg"]),
        planner_config["edge_samples"],planner_config["swept_max_joint_step_rad"],
        planner_config,collision_fn,cancel_event,progress_callback,orientation_offset)
    selected,failed_waypoint,reason,diagnostic_q=_candidate_layers(*search_args)
    if selected is None and failed_waypoint > 0:
        selected,failed_waypoint,reason,diagnostic_q=_candidate_layers(*search_args, expanded=True)
    if selected is None:
        return failed(reason,failed_waypoint,diagnostic_q)
    result=[]
    joint_metrics=[_joint_metrics(model,item[0]) for item in selected]
    for i,((q,R,roll,pos_error),surface_p,n,metrics) in enumerate(zip(selected,points,normals,joint_metrics)):
        p_actual,R_actual=tcp_pose(model,q)
        Rerr=R.T@R_actual
        angle=float(np.arccos(np.clip((np.trace(Rerr)-1)/2,-1,1)))
        vee=np.array([Rerr[2,1]-Rerr[1,2],Rerr[0,2]-Rerr[2,0],Rerr[1,0]-Rerr[0,1]])
        rotvec=vee*.5 if angle<1e-7 else vee*(angle/(2*np.sin(angle)))
        p_tcp=surface_p-arc_length*R[:,2]
        p_contact,_=site_pose(model,q,"contact_tip")
        contact_to_work=float(np.dot(surface_p-p_contact,R_actual[:,2]))
        ctwd_error=abs(contact_to_work-expected_ctwd)
        wire_to_seam=float(np.linalg.norm(p_actual-surface_p))
        nozzle_clearance=_nozzle_clearance_m(model,q)
        result.append(PlannedWaypoint(i,tuple(p_tcp),R.tolist(),tuple(q),float(roll),
            ctwd_error,float(pos_error),float(rotvec[0]),float(rotvec[1]),collision_fn(q),
            wire_to_seam,contact_to_work,nozzle_clearance,*metrics,0))
    angle_tolerance = np.deg2rad(planner_config["angle_tolerance_deg"])
    for waypoint in result:
        if waypoint.ctwd_error_m > planner_config["position_tolerance_m"]:
            return failed(
                f"waypoint {waypoint.index}: CTWD error {waypoint.ctwd_error_m * 1000:.2f} mm "
                f"exceeds {planner_config['position_tolerance_m'] * 1000:.2f} mm",
                waypoint.index)
        if abs(waypoint.work_angle_error_rad) > angle_tolerance:
            return failed(
                f"waypoint {waypoint.index}: work-angle error "
                f"{np.rad2deg(waypoint.work_angle_error_rad):.2f} deg exceeds "
                f"{planner_config['angle_tolerance_deg']:.2f} deg", waypoint.index)
        if abs(waypoint.travel_angle_error_rad) > angle_tolerance:
            return failed(
                f"waypoint {waypoint.index}: travel-angle error "
                f"{np.rad2deg(waypoint.travel_angle_error_rad):.2f} deg exceeds "
                f"{planner_config['angle_tolerance_deg']:.2f} deg", waypoint.index)
    first_tcp=points[0]-arc_length*selected[0][1][:,2]
    approach_target=first_tcp-planner_config["approach_distance_m"]*selected[0][1][:,2]
    q_approach=solve_ik(model,approach_target,selected[0][1],seed=selected[0][0])
    if q_approach is None or collision_fn(q_approach):
        return failed("approach pose is unreachable or in collision",0)
    approach_path=_connect(model,q_approach,selected[0][0],planner_config,collision_fn,cancel_event)
    last_tcp=points[-1]-arc_length*selected[-1][1][:,2]
    retract_target=last_tcp-planner_config["approach_distance_m"]*selected[-1][1][:,2]
    q_retract=solve_ik(model,retract_target,selected[-1][1],seed=selected[-1][0])
    if q_retract is None or collision_fn(q_retract):
        return failed("retract pose is unreachable or in collision",len(result)-1)
    retract_path=_connect(model,selected[-1][0],q_retract,planner_config,collision_fn,cancel_event)
    if approach_path is None: return failed("no collision-free approach path",0)
    if retract_path is None: return failed("no collision-free retract path",len(result)-1)
    # Validate chosen weld, approach and retract paths at the configured joint step.
    sweep_samples=0;max_jump=0.
    paths=(approach_path,[item[0] for item in selected],retract_path)
    for path_index,path in enumerate(paths):
        _check_cancel(cancel_event)
        for edge_index,(q0,q1) in enumerate(zip(path,path[1:])):
            delta=float(np.max(np.abs(np.asarray(q1)-np.asarray(q0))));max_jump=max(max_jump,delta)
            if delta>planner_config["max_joint_jump_rad"]:
                return failed(f"joint jump {delta:.3f} rad exceeds limit")
            free,count=_swept_check(model,q0,q1,planner_config["swept_max_joint_step_rad"],collision_fn,cancel_event);sweep_samples+=count
            if path_index==1: result[edge_index+1].swept_samples=count
            if not free:return failed("swept collision along selected path")
    tcp_points=np.asarray([point-arc_length*item[1][:,2]
                           for point,item in zip(points,selected)])
    length=float(np.sum(np.linalg.norm(np.diff(tcp_points,axis=0),axis=1)))
    try:
        trajectory,speed_error,path_error=_timed_trajectory(model,tcp_points,[item[1] for item in selected],selected[0][0],weld_config,planner_config,
            collision_fn,cancel_event,progress_callback)
    except RuntimeError as exc:
        return failed(str(exc))
    return PlanResult(True,None,None,result,tuple(q_approach),tuple(q_retract),
                      [tuple(q) for q in approach_path],[tuple(q) for q in retract_path],
                      length/float(weld_config["speed_m_s"]),sweep_samples,time.perf_counter()-plan_started,
                      trajectory,speed_error,path_error,max_jump)


def plan_seam(model,seam,T_world_part,weld_config,planner_config,
              progress_callback=None,cancel_event=None,collision_cache=None,
              orientation_offset_rpy_deg=(0.0,0.0,0.0)):
    """Plan synchronously; callbacks run on the caller's thread."""
    started=time.perf_counter()
    try:
        return _plan_seam_impl(model,seam,T_world_part,weld_config,planner_config,
            collision_cache,progress_callback,cancel_event,orientation_offset_rpy_deg)
    except _PlanningCancelled:
        return PlanResult(False,"cancelled",None,[],computation_time_s=time.perf_counter()-started)


def plan_seam_sequence(model, seams, weld_config, planner_config,
                       progress_callback=None,cancel_event=None,
                       orientation_offset_rpy_deg=(0.0,0.0,0.0)):
    """Plan ordered (SeamPath, T_world_part) pairs and connect each seam safely."""
    plans=[]
    transitions=[]
    transition_swept=[]
    total_weld_time=0.0
    collision_cache=_CollisionCache(model)
    for index,(seam,T_world_part) in enumerate(seams):
        _check_cancel(cancel_event)
        plan=plan_seam(model,seam,T_world_part,weld_config,planner_config,
            progress_callback,cancel_event,collision_cache,orientation_offset_rpy_deg)
        if not plan.success:
            return SequenceResult(False,plan.reason,index,plans+[plan],transitions,total_weld_time,transition_swept)
        if plans:
            transition=_connect(model,plans[-1].retract_q,plan.approach_q,planner_config,collision_cache,cancel_event)
            if transition is None:
                return SequenceResult(False,"no collision-free transition between seams",index,plans+[plan],transitions,total_weld_time,transition_swept)
            transitions.append([tuple(q) for q in transition])
            checked=0
            for q0,q1 in zip(transition,transition[1:]):
                free,count=_swept_check(model,q0,q1,planner_config["swept_max_joint_step_rad"],collision_cache,cancel_event)
                checked+=count
                if not free:
                    return SequenceResult(False,"swept collision in free-space transition",index,plans+[plan],transitions,total_weld_time,transition_swept+[checked])
            transition_swept.append(checked)
        plans.append(plan)
        total_weld_time+=plan.travel_time_s
    return SequenceResult(True,None,None,plans,transitions,total_weld_time,transition_swept)


def _connect(model,q_start,q_goal,cfg,collision_fn=None,cancel_event=None):
    q_start=np.asarray(q_start,float); q_goal=np.asarray(q_goal,float)
    if _edge_free(model,q_start,q_goal,max_step_rad=cfg["swept_max_joint_step_rad"],
                  collision_fn=collision_fn,cancel_event=cancel_event): return [q_start,q_goal]
    lower=[]; upper=[]
    for j in range(model.njnt):
        adr=model.jnt_qposadr[j]
        if model.jnt_limited[j]: lo,hi=model.jnt_range[j]
        else: lo,hi=-2*np.pi,2*np.pi
        lower.append(lo); upper.append(hi)
    lower=np.asarray(lower); upper=np.asarray(upper); rng=np.random.default_rng(cfg["rrt_seed"])
    trees=[([np.asarray(q_start,float)],[-1]),([np.asarray(q_goal,float)],[-1])]
    step=cfg["rrt_step_rad"]
    def extend(tree,target):
        _check_cancel(cancel_event)
        nodes,parents=tree; ix=int(np.argmin([np.linalg.norm(q-target) for q in nodes])); near=nodes[ix]
        delta=target-near; distance=np.linalg.norm(delta)
        candidate=target.copy() if distance<=step else near+delta*(step/distance)
        if not _limits_ok(model,candidate) or not _edge_free(model,near,candidate,
            max_step_rad=cfg["swept_max_joint_step_rad"],collision_fn=collision_fn,
            cancel_event=cancel_event): return "trapped",None
        nodes.append(candidate); parents.append(ix)
        return ("reached" if distance<=step else "advanced"),len(nodes)-1
    def trace(tree,index):
        nodes,parents=tree; out=[]
        while index>=0: out.append(nodes[index]); index=parents[index]
        return out[::-1]
    for _ in range(cfg["rrt_max_iterations"]):
        _check_cancel(cancel_event)
        side=_%2; other=1-side; ta=trees[side]; tb=trees[other]
        target=trees[other][0][0] if rng.random()<.25 else rng.uniform(lower,upper)
        status,ia=extend(ta,target)
        if ia is None: continue
        while True:
            status_b,ib=extend(tb,ta[0][ia])
            if status_b!="advanced": break
        if status_b=="reached":
            path_a=trace(ta,ia); path_b=trace(tb,ib)
            if side==0: return path_a+path_b[::-1][1:]
            return path_b+path_a[::-1][1:]
    return None
