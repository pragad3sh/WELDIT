import numpy as np
from weldit.core.scene import PartDesign, PartInstance, Scene, SimulatedWorkpiece, mesh_hash
from weldit.core.transforms import transform_from_rpy_translation, inverse_transform, compose_transforms
from weldit.core.torch_frames import (torch_rotation_part_tcp, nozzle_direction_from_tcp_rotation,
                                      tcp_axis_from_nozzle_point)


def test_selected_nozzle_point_defines_tcp_axis():
    tcp = np.array([0.0, 0.125, 0.3904])
    nozzle = np.array([0.0002, 0.1096, 0.3742])
    axis = tcp_axis_from_nozzle_point(tcp, nozzle)
    expected = (tcp - nozzle) / np.linalg.norm(tcp - nozzle)
    assert np.allclose(axis, expected)
    assert np.isclose(np.linalg.norm(axis), 1.0)


def test_zero_angle_nozzle_line_is_perpendicular_to_surface():
    normal = np.array([0.2, -0.3, 0.9], dtype=float)
    normal /= np.linalg.norm(normal)
    tangent = np.cross(normal, [0.0, 1.0, 0.0])
    for roll in (-1.2, 0.0, 0.7):
        R_part_tcp = torch_rotation_part_tcp(tangent, normal, 0.0, 0.0, roll)
        line_to_nozzle = nozzle_direction_from_tcp_rotation(R_part_tcp)
        assert np.allclose(line_to_nozzle, normal, atol=1e-8)
        assert abs(float(np.dot(line_to_nozzle, tangent))) < 1e-8


def test_transform_round_trip():
    T_world_part = transform_from_rpy_translation([.3, -.2, .7], [.1, -.3, .8])
    T_part_world = inverse_transform(T_world_part)
    assert np.allclose(compose_transforms(T_world_part, T_part_world), np.eye(4))


def test_torch_frame_zero_angles_and_positive_roll_sign():
    R=torch_rotation_part_tcp([1,0,0],[0,0,1])
    assert np.allclose(R[:,0],[1,0,0])
    assert np.allclose(R[:,2],[0,0,-1])
    rolled=torch_rotation_part_tcp([1,0,0],[0,0,1],roll_rad=np.pi/2)
    assert np.allclose(rolled[:,0],[0,-1,0],atol=1e-7)


def test_scene_save_load_and_instances(tmp_path):
    design_hash = mesh_hash(b"fixture")
    scene = Scene()
    scene.add_design(PartDesign(design_hash, "fixture.stl", weld_paths=[[[0,0,0],[1,0,0]]]))
    A = transform_from_rpy_translation([1,0,0], [0,0,0]).tolist()
    B = transform_from_rpy_translation([0,2,0], [0,0,0]).tolist()
    scene.add_instance(PartInstance("a", design_hash, A))
    scene.add_instance(PartInstance("b", design_hash, B))
    scene.add_workpiece(SimulatedWorkpiece("physical-a", design_hash, A))
    assert np.allclose(scene.instance_paths_in_world("a")[0], [[1,0,0],[2,0,0]])
    assert np.allclose(scene.instance_paths_in_world("b")[0], [[0,2,0],[1,2,0]])
    scene.select("a"); scene.hovered_id = "b"
    path = tmp_path / "scene.json"; scene.save(path)
    restored = Scene.load(path)
    assert restored.selected_id == "a" and restored.hovered_id == "b"
    assert restored.workpieces["physical-a"].design_hash == design_hash
    assert list(i.id for i in restored.obstacle_instances("a")) == ["b"]
    restored.remove_instance("a")
    assert restored.selected_id is None
