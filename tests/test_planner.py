import yaml
import numpy as np
import pytest
from weldit.core.path import SeamPath,SeamWaypoint
from weldit.sim.scene_builder import build_scene
from weldit.sim.kinematics import collision_report, tcp_pose
from weldit.sim.planner import plan_seam,plan_seam_sequence,_connect,_edge_free,preview_seam_start
from test_sim_scene import four_part_scene
from scipy.spatial.transform import Rotation


def _setup():
    scene=four_part_scene(); model=build_scene(scene)
    with open("config/weldit.yaml",encoding="utf-8") as f: cfg=yaml.safe_load(f)
    return scene,model,cfg


@pytest.mark.slow
def test_t_joint_seam_plan_and_safe_transitions():
    scene,model,cfg=_setup(); instance=scene.instances["t_joint_1"]
    seam=SeamPath("t_joint_top_fillet",tuple(SeamWaypoint((.02,y,.02),(0,1,0),(1,0,0),(0,0,1)) for y in (-.015,0,.015)))
    plan=plan_seam(model,seam,instance.T_world_part,cfg["weld"],cfg["planner"])
    assert plan.success
    assert len(plan.waypoints)==3
    assert max(w.ctwd_error_m for w in plan.waypoints)<=cfg["planner"]["position_tolerance_m"]
    assert max(abs(w.work_angle_error_rad) for w in plan.waypoints)<=np.deg2rad(cfg["planner"]["angle_tolerance_deg"])
    assert max(abs(w.travel_angle_error_rad) for w in plan.waypoints)<=np.deg2rad(cfg["planner"]["angle_tolerance_deg"])
    assert max(w.ctwd_error_m for w in plan.waypoints)<.0005
    assert max(abs(w.wire_tip_to_seam_m-cfg["weld"]["arc_length_m"])
               for w in plan.waypoints)<.0005
    assert max(abs(w.contact_tip_to_work_m-cfg["weld"]["ctwd_m"])
               for w in plan.waypoints)<.0005
    assert min(w.nozzle_clearance_m for w in plan.waypoints)>0.0
    assert max(abs(w.work_angle_error_rad) for w in plan.waypoints)<np.deg2rad(.1)
    assert max(abs(w.travel_angle_error_rad) for w in plan.waypoints)<np.deg2rad(.1)
    assert all(not w.collisions for w in plan.waypoints)
    assert plan.travel_time_s==6.0
    override=SeamPath(seam.id,seam.waypoints,parameters={"speed_m_s":.01})
    faster=plan_seam(model,override,instance.T_world_part,cfg["weld"],cfg["planner"])
    assert faster.success and faster.travel_time_s==3.0
    assert plan.swept_samples>=6
    assert plan.computation_time_s>0
    assert plan.max_joint_jump_rad<=cfg["planner"]["max_joint_jump_rad"]
    assert plan.trajectory and abs(plan.trajectory[-1]["time_s"]-plan.travel_time_s)<1e-6
    assert plan.trajectory_max_speed_error_fraction<1e-6
    assert plan.trajectory_max_path_error_m<=cfg["planner"]["tcp_path_tolerance_m"]
    assert plan.trajectory_max_path_error_m<.0005
    assert all(w.joint_margin_rad>0 and 0<=w.joint_margin_fraction<=.5 and w.manipulability>0 for w in plan.waypoints)
    for q in plan.approach_path+plan.retract_path:
        assert not collision_report(model,q)


@pytest.mark.slow
def test_reorientation_offset_is_used_for_every_seam_waypoint():
    scene,model,cfg=_setup(); instance=scene.instances["t_joint_1"]
    seam=SeamPath("t_joint_reoriented",tuple(
        SeamWaypoint((.02,y,.02),(0,1,0),(1,0,0),(0,0,1)) for y in (-.015,0,.015)))
    offset=(2.0,-1.0,1.5)
    plan=plan_seam(model,seam,instance.T_world_part,cfg["weld"],cfg["planner"],
                   orientation_offset_rpy_deg=offset)
    assert plan.success, plan.reason
    delta=Rotation.from_euler("xyz",offset,degrees=True).as_matrix()
    for waypoint in plan.waypoints:
        p_actual,R_actual=tcp_pose(model,waypoint.q)
        assert np.allclose(R_actual,waypoint.R_world_tcp,atol=2e-3)
        assert np.linalg.norm(p_actual-np.asarray(waypoint.p_world_tcp))<.0005
    assert len(plan.waypoints)==len(seam.waypoints)


@pytest.mark.slow
def test_unreachable_seam_returns_first_failed_waypoint():
    scene,model,cfg=_setup(); instance=scene.instances["t_joint_1"]
    seam=SeamPath("outside_workspace",(SeamWaypoint((3,3,3),(1,0,0),(0,0,1)),SeamWaypoint((3.1,3,3),(1,0,0),(0,0,1))))
    plan=plan_seam(model,seam,instance.T_world_part,cfg["weld"],cfg["planner"])
    assert not plan.success
    assert plan.failed_waypoint==0
    assert plan.reason
    assert plan.computation_time_s>0




@pytest.mark.slow
def test_l_bracket_root_fillet_plans_with_four_parts_as_obstacles():
    scene,_,cfg=_setup()
    # Move the L bracket to the clear south side of the table; keep all three T joints.
    instance=scene.instances["l_bracket_0"]
    instance.T_world_part=np.eye(4)
    instance.T_world_part[:3,3]=[-.35,-.25,.75]
    scene.workpieces[instance.workpiece_id].T_world_part=instance.T_world_part.tolist()
    model=build_scene(scene)
    seam=SeamPath("l_bracket_root_fillet",tuple(
        SeamWaypoint((-.07,y,.02),(0,1,0),(1,0,0),(0,0,1)) for y in (-.015,0,.015)
    ))
    plan=plan_seam(model,seam,instance.T_world_part,cfg["weld"],cfg["planner"])
    assert plan.success, plan.reason
    assert len(plan.waypoints)==3
    assert max(w.ctwd_error_m for w in plan.waypoints)<=cfg["planner"]["position_tolerance_m"]
    assert max(abs(w.work_angle_error_rad) for w in plan.waypoints)<=np.deg2rad(cfg["planner"]["angle_tolerance_deg"])
    assert max(abs(w.travel_angle_error_rad) for w in plan.waypoints)<=np.deg2rad(cfg["planner"]["angle_tolerance_deg"])
    assert max(w.ctwd_error_m for w in plan.waypoints)<.0005
    assert max(abs(w.wire_tip_to_seam_m-cfg["weld"]["arc_length_m"])
               for w in plan.waypoints)<.0005
    assert max(abs(w.contact_tip_to_work_m-cfg["weld"]["ctwd_m"])
               for w in plan.waypoints)<.0005
    assert min(w.nozzle_clearance_m for w in plan.waypoints)>0.0
    assert max(abs(w.work_angle_error_rad) for w in plan.waypoints)<np.deg2rad(.1)
    assert max(abs(w.travel_angle_error_rad) for w in plan.waypoints)<np.deg2rad(.1)
    assert plan.trajectory_max_speed_error_fraction<1e-6
    assert plan.trajectory_max_path_error_m<.0005
    assert all(not w.collisions for w in plan.waypoints)
    for q in plan.approach_path+plan.retract_path:
        assert not collision_report(model,q)


@pytest.mark.slow
def test_t_and_l_sequence_has_collision_free_transition():
    scene,_,cfg=_setup()
    l_instance=scene.instances["l_bracket_0"]
    l_instance.T_world_part=np.eye(4)
    l_instance.T_world_part[:3,3]=[-.35,-.25,.75]
    scene.workpieces[l_instance.workpiece_id].T_world_part=l_instance.T_world_part.tolist()
    model=build_scene(scene)
    t_instance=scene.instances["t_joint_1"]
    t_seam=SeamPath("t_joint_top_fillet",tuple(
        SeamWaypoint((.02,y,.02),(0,1,0),(1,0,0),(0,0,1)) for y in (-.015,0,.015)
    ))
    l_seam=SeamPath("l_bracket_root_fillet",tuple(
        SeamWaypoint((-.07,y,.02),(0,1,0),(1,0,0),(0,0,1)) for y in (-.015,0,.015)
    ))
    result=plan_seam_sequence(model,[(t_seam,t_instance.T_world_part),(l_seam,l_instance.T_world_part)],cfg["weld"],cfg["planner"])
    assert result.success, result.reason
    assert result.failed_seam is None
    assert len(result.seam_plans)==2
    assert len(result.transition_paths)==1
    assert len(result.transition_swept_samples)==1 and result.transition_swept_samples[0]>=2
    assert np.isclose(result.estimated_weld_time_s,12.0)
    assert all(not collision_report(model,q) for path in result.transition_paths for q in path)


@pytest.mark.slow
def test_rrt_connect_routes_around_blocked_joint_interpolation():
    scene,_,cfg=_setup()
    model=build_scene(scene)
    # Fixed clear endpoints for the current configured nozzle/TCP geometry.
    q_start=np.array([-4.560040524613633,-1.181981392245078,2.6644561134141647,
                      2.752605600438338,-3.260752349911174,-2.1834507239550995])
    q_goal=np.array([-3.4793387076125346,-.7214370607181707,1.654856011331317,
                     2.6036940207356545,-5.837200618358291,-2.2444546460375623])
    assert not collision_report(model,q_start)
    assert not collision_report(model,q_goal)
    assert not _edge_free(model,q_start,q_goal,cfg["planner"]["edge_samples"])
    path=_connect(model,q_start,q_goal,cfg["planner"])
    assert path is not None
    assert len(path)>2
    assert np.allclose(path[0],q_start)
    assert np.allclose(path[-1],q_goal)
    assert all(_edge_free(model,q0,q1,cfg["planner"]["edge_samples"]) for q0,q1 in zip(path,path[1:]))




@pytest.mark.slow
def test_locked_preview_rotation_survives_changed_waypoint_frames():
    scene, model, cfg = _setup()
    pose = scene.instances["t_joint_1"].T_world_part
    seam = SeamPath("lock_reference", tuple(
        SeamWaypoint((.02,y,.02),(0,1,0),(1,0,0),(0,0,1))
        for y in (-.015,0,.015)))
    reference = plan_seam(model,seam,pose,cfg["weld"],cfg["planner"])
    assert reference.success, reference.reason
    first = reference.waypoints[0]
    settings = dict(cfg["planner"], locked_rotation_world_tcp=first.R_world_tcp,
                    initial_q=first.q)
    changed = SeamPath("locked", tuple(
        SeamWaypoint((.02,y,.02),(0,-1 if i == 1 else 1,0),(1,0,0),(0,0,1))
        for i,y in enumerate((-.015,0,.015))))
    result = plan_seam(model,changed,pose,cfg["weld"],settings)
    assert result.success, result.reason
    for waypoint in result.waypoints:
        _, actual = tcp_pose(model,waypoint.q)
        error = Rotation.from_matrix(actual @ np.asarray(first.R_world_tcp).T).magnitude()
        assert error < np.deg2rad(cfg["planner"]["ik_polish_angle_tolerance_deg"])


def test_reorient_preview_aims_calibrated_nozzle_line_at_table_normal(monkeypatch):
    from types import SimpleNamespace
    normal_a = np.array([0.0, 0.0, 1.0])
    normal_b = np.array([0.0, 1.0, 0.0])
    seam = SeamPath("perpendicular-start", (
        SeamWaypoint((0, 0, 0), (1, 0, 0), tuple(normal_a), tuple(normal_b)),
        SeamWaypoint((.01, 0, 0), (1, 0, 0), tuple(normal_a), tuple(normal_b))),
        parameters={"work_angle_deg": 18.0, "travel_angle_deg": 12.0})
    seen_rotations = []
    q = np.zeros(6)
    monkeypatch.setattr("weldit.sim.planner.solve_ik",
                        lambda model, target, R, **kwargs: (seen_rotations.append(R.copy()) or q))
    monkeypatch.setattr("weldit.sim.planner._limits_ok", lambda model, value: True)
    monkeypatch.setattr("weldit.sim.planner.collision_report", lambda model, value: [])
    model = SimpleNamespace(nq=6)
    preview = preview_seam_start(
        model, seam, np.eye(4), {"arc_length_m": .002},
        {"roll_coarse_samples_deg": [0.0], "roll_samples_deg": [0.0],
         "ik_seeds_rad": [], "ik_polish_position_tolerance_m": 1e-4,
         "ik_polish_angle_tolerance_deg": 0.1},
        (0.0, 0.0, 0.0), q, perpendicular_start=True,
        table_normal_world=(0.0, 1.0, 0.0))
    with pytest.raises(StopIteration) as stopped:
        next(preview)
    result_q, _, error = stopped.value.value
    assert result_q is q and not error
    expected = np.array([0.0, 1.0, 0.0])
    line_tcp_to_nozzle = -seen_rotations[0][:, 2]
    assert np.allclose(line_tcp_to_nozzle, expected, atol=1e-8)
    assert np.isclose(np.dot(line_tcp_to_nozzle, expected), 1.0)
