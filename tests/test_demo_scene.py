from weldit.app.demo_scene import make_demo_scene, make_single_part_scene


def test_drawing_demo_is_one_t_joint_workpiece_and_instance():
    scene = make_single_part_scene()
    assert len(scene.designs) == 1
    assert len(scene.workpieces) == 1
    assert len(scene.instances) == 1
    instance = next(iter(scene.instances.values()))
    workpiece = next(iter(scene.workpieces.values()))
    assert instance.design_hash == workpiece.design_hash
    assert instance.workpiece_id == workpiece.id


def test_legacy_demo_remains_three_t_joints_and_one_l_bracket():
    scene = make_demo_scene()
    assert len(scene.workpieces) == len(scene.instances) == 4
    part_paths = [scene.designs[item.design_hash].mesh_path
                  for item in scene.workpieces.values()]
    assert sum("t_joint" in path for path in part_paths) == 3
    assert sum("l_bracket" in path for path in part_paths) == 1
