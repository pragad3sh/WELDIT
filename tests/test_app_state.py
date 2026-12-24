import numpy as np
import pytest
import pytest
from pathlib import Path
from weldit.core.app_state import AppState
from weldit.core.scene import PartDesign,PartInstance
from weldit.core.path import SeamPath,SeamWaypoint


def test_app_state_scene_selection_and_plan_invalidation():
    state=AppState();design=PartDesign('hash','part.stl')
    state.add_design(design);instance=state.add_instance(design,np.eye(4),'manual')
    state.select(instance.id);state.hover(instance.id);state.set_current_plan({'ok':True})
    state.update_instance_pose(instance.id,np.eye(4))
    assert state.scene.selected_id==instance.id and state.scene.hovered_id==instance.id
    assert state.current_plan is None and state.plan_stale
    state.set_current_plan({'ok':True})
    path=SeamPath('s',(SeamWaypoint((0,0,0),(1,0,0),(0,0,1)),SeamWaypoint((1,0,0),(1,0,0),(0,0,1))))
    state.update_design_paths('hash',[path])
    assert state.current_plan is None and state.plan_stale
    state.remove_instance(instance.id)
    assert state.scene.selected_id is None and state.scene.hovered_id is None


def test_sync_result_replaces_only_synced_instances_and_keeps_scan_metadata():
    state=AppState();state.add_design(PartDesign('hash','part.stl'))
    manual=PartInstance('manual','hash',np.eye(4).tolist(),'manual');old=PartInstance('old','hash',np.eye(4).tolist(),'sync')
    state.scene.add_instance(manual);state.scene.add_instance(old);state.set_scan_metadata({'points':42})
    fresh=PartInstance('fresh','hash',np.eye(4).tolist(),'sync',.91)
    state.apply_sync_result([fresh])
    assert set(state.scene.instances)=={'manual','fresh'}
    assert state.latest_scan_metadata=={'points':42} and [item.id for item in state.sync_result['instances']]==['fresh']
    with pytest.raises(ValueError):state.apply_sync_result([fresh,fresh])


def test_app_state_rebuild_uses_scene_without_importing_mujoco():
    state=AppState();design=PartDesign('h','x.stl');state.add_design(design)
    observed=state.rebuild_model(lambda scene:(scene,len(scene.designs)))
    assert observed[0] is state.scene and observed[1]==1


@pytest.mark.slow
def test_app_state_rebuilds_real_mujoco_model_with_two_instances():
    import mujoco
    from weldit.core.scene import mesh_hash
    from weldit.sim.scene_builder import build_scene

    path=Path("assets")/"parts"/"t_joint.stl"
    digest=mesh_hash(path.read_bytes())
    state=AppState()
    design=PartDesign(digest,path.as_posix())
    state.add_design(design)
    first_workpiece=state.add_workpiece(design,np.eye(4),"physical-first")
    first=state.add_instance(design,np.eye(4),workpiece_id=first_workpiece.id)
    T_world_part=np.eye(4);T_world_part[0,3]=-.30
    second_workpiece=state.add_workpiece(design,T_world_part,"physical-second")
    second=state.add_instance(design,T_world_part,workpiece_id=second_workpiece.id)
    model=state.rebuild_model(build_scene)

    assert len(state.scene.instances)==2
    geom_names=[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,geom_id) or ""
                for geom_id in range(model.ngeom)]
    for instance in (first,second):
        collision_ids=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,name)
                       for name in geom_names if name.startswith(f"workpiece_{instance.workpiece_id}_")]
        assert collision_ids and all(geom_id>=0 for geom_id in collision_ids)

