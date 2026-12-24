import pytest


@pytest.mark.slow
def test_vtk_cell_picker_resolves_each_part_actor_in_four_part_scene():
    import pyvista as pv
    import vtk

    from weldit.app.picking import InstanceActorRegistry

    plotter = pv.Plotter(off_screen=True, window_size=(500, 400))
    registry = InstanceActorRegistry()
    centers = [(-1.2, 0, 0), (-0.4, 0, 0), (0.4, 0, 0), (1.2, 0, 0)]
    expected = []
    try:
        for index, center in enumerate(centers):
            instance_id = ("t_joint_0", "t_joint_1", "t_joint_2", "l_bracket_0")[index]
            actor = plotter.add_mesh(pv.Cube(center=center), color="#59768b")
            registry.register(actor, instance_id)
            expected.append(instance_id)
        plotter.camera_position = [(0, 0, 6), (0, 0, 0), (0, 1, 0)]
        plotter.render()
        picker = vtk.vtkCellPicker()
        picker.SetTolerance(0.0005)
        renderer = plotter.renderer
        for center, instance_id in zip(centers, expected):
            renderer.SetWorldPoint(*map(float, center), 1.0)
            renderer.WorldToDisplay()
            x, y, _ = renderer.GetDisplayPoint()
            assert picker.Pick(int(x), int(y), 0, renderer)
            assert registry.resolve(picker.GetActor()) == instance_id
    finally:
        plotter.close()
