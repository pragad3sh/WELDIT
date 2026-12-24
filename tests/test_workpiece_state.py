import numpy as np

from weldit.core.app_state import AppState
from weldit.core.scene import PartDesign


def test_workpiece_scan_accept_delete_and_table_reset_transitions():
    state = AppState()
    design = PartDesign("design-hash", "part.stl", name="T joint")
    state.add_design(design)
    T_world_part = np.eye(4)
    T_world_part[0, 3] = -0.5
    workpiece = state.add_workpiece(design, T_world_part, "physical-1")
    assert state.scene.workpieces[workpiece.id] is workpiece
    assert state.scene.instances == {}

    scan = {"point_count": 1536, "cluster_count": 1}
    state.set_scan_metadata(scan)
    assert state.latest_scan_metadata == scan
    accepted = state.add_instance(design, T_world_part, source="sync",
                                  match_score=0.93, workpiece_id=workpiece.id)
    state.select(accepted.id)
    state.hover(accepted.id)
    assert accepted.workpiece_id == workpiece.id
    assert state.scene.selected_id == accepted.id
    assert state.scene.hovered_id == accepted.id

    state.remove_workpiece(workpiece.id)
    assert workpiece.id not in state.scene.workpieces
    assert accepted.id not in state.scene.instances
    assert state.scene.selected_id is None
    assert state.scene.hovered_id is None

    state.add_workpiece(design, T_world_part, "physical-2")
    draw_only = state.add_instance(design, T_world_part, source="manual")
    state.set_scan_metadata(scan)
    state.reset_table()
    assert state.scene.workpieces == {}
    assert state.scene.instances == {}
    assert state.scene.designs == {design.mesh_hash: design}
    assert state.latest_scan_metadata is None
    assert state.sync_result is None
    assert draw_only.id not in state.scene.instances
