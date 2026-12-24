import numpy as np
import trimesh

from weldit.core.scene import PartDesign, Scene
from weldit.core.registration import (
    RegistrationResult,
    _visible_surface_errors,
    match_scene_designs,
    render_expected_depth,
)
from scripts.eval_registration import pose_error, symmetry_transforms
from scipy.spatial import cKDTree


def _camera_cfg(width=160, height=120):
    return {
        "camera_position_world_m": [0.0, 0.0, 2.0],
        "camera_rotation_world": np.eye(3),
        "camera_fovy_deg": 55.0,
        "camera_resolution": [width, height],
        "surface_consistency_tolerance_m": 0.012,
        "surface_render_padding_px": 2,
        "surface_pixel_radius": 1,
        "max_missing_visible_surface_fraction": 0.25,
        "max_scan_empty_space_fraction": 0.25,
        "design_score_margin": 0.10,
        "design_score_weights": {
            "observed_overlap": 0.35,
            "model_support": 0.25,
            "visible_surface": 0.25,
            "empty_space_fit": 0.15,
        },
        "cluster_eps_m": 0.025,
        "min_points": 100,
        "multi_cluster_min_overlap_fraction": 0.7,
    }


def test_expected_depth_zbuffer_and_visible_surface_reject_wrong_extent():
    truth_mesh = trimesh.creation.box(extents=(0.4, 0.3, 0.1))
    wrong_mesh = trimesh.creation.box(extents=(0.2, 0.3, 0.1))
    T_world_part = np.eye(4)
    T_world_part[2, 3] = 0.5
    cfg = _camera_cfg()
    truth_depth = render_expected_depth(truth_mesh, T_world_part, cfg)
    cfg["depth_image"] = truth_depth

    vv, uu = np.nonzero(np.isfinite(truth_depth))
    z = truth_depth[vv, uu]
    fovy = np.deg2rad(cfg["camera_fovy_deg"])
    fy = len(range(cfg["camera_resolution"][1])) / (2 * np.tan(fovy / 2))
    fx = fy
    p_camera = np.column_stack((
        (uu - (cfg["camera_resolution"][0] - 1) / 2) * z / fx,
        ((cfg["camera_resolution"][1] - 1) / 2 - vv) * z / fy,
        -z,
    ))
    points_world = p_camera @ cfg["camera_rotation_world"].T + cfg["camera_position_world_m"]

    correct_missing, correct_empty = _visible_surface_errors(
        truth_mesh, T_world_part, points_world, cfg
    )
    wrong_missing, wrong_empty = _visible_surface_errors(
        wrong_mesh, T_world_part, points_world, cfg
    )
    assert correct_missing < 0.01
    assert correct_empty < 0.01
    assert wrong_empty > cfg["max_scan_empty_space_fraction"]
    assert wrong_missing <= correct_missing + 0.01


def test_scene_matching_compares_all_designs_and_applies_margin(monkeypatch):
    import weldit.core.registration as registration

    scene = Scene()
    scene.add_design(PartDesign("t", "t.stl"))
    scene.add_design(PartDesign("l", "l.stl"))
    t_mesh = trimesh.creation.box()
    l_mesh = trimesh.creation.box()
    t_mesh.metadata["mock_score"] = 0.82
    l_mesh.metadata["mock_score"] = 0.77

    def fake_register(mesh, points, table_z, cfg):
        return RegistrationResult(
            "FOUND", "fixture", np.eye(4), 0.0, 0.0,
            overlap_fraction=0.9,
            model_support_fraction=0.9,
            identity_score=mesh.metadata["mock_score"],
        )

    monkeypatch.setattr(registration, "_register_component", fake_register)
    points = np.asarray([(i * 0.001, j * 0.001, 0.5)
                         for i in range(10) for j in range(10)])
    cfg = _camera_cfg()
    ambiguous = match_scene_designs(scene, {"t": t_mesh, "l": l_mesh}, points, 0.5, cfg)
    assert len(ambiguous) == 1
    assert ambiguous[0].status == "AMBIGUOUS"
    assert ambiguous[0].design_id is None
    assert [item.design_id for item in ambiguous[0].candidates] == ["t", "l"]

    l_mesh.metadata["mock_score"] = 0.60
    found = match_scene_designs(scene, {"t": t_mesh, "l": l_mesh}, points, 0.5, cfg)
    assert found[0].status == "FOUND"
    assert found[0].design_id == "t"
    assert np.isclose(found[0].score_margin, 0.22)


def test_pose_evaluation_counts_only_exact_shape_symmetries():
    truth = np.eye(4)
    box_flip = np.eye(4)
    box_flip[:3, :3] = np.diag([1.0, -1.0, -1.0])
    position_error, rotation_error, symmetric_flip = pose_error(
        box_flip, truth, "box_hole"
    )
    assert np.isclose(position_error, 0.0)
    assert np.isclose(rotation_error, 0.0)
    assert symmetric_flip

    l_flip = np.eye(4)
    l_flip[:3, :3] = box_flip[:3, :3]
    position_error, rotation_error, symmetric_flip = pose_error(l_flip, truth, "l_bracket")
    assert np.isclose(position_error, 0.0)
    assert rotation_error > 179.0
    assert not symmetric_flip


def test_configured_symmetry_transforms_preserve_fixture_meshes():
    for name in ("t_joint", "l_bracket", "box_hole"):
        mesh = trimesh.load(f"assets/parts/{name}.stl", force="mesh")
        vertices = np.asarray(mesh.vertices)
        tree = cKDTree(vertices)
        for T_local_equivalent in symmetry_transforms(name):
            transformed = (T_local_equivalent[:3, :3] @ vertices.T).T + T_local_equivalent[:3, 3]
            distances, _ = tree.query(transformed, k=1)
            assert distances.max() < 1e-6, (name, distances.max())
