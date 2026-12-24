import numpy as np
import pytest
import trimesh

from weldit.app.path_tool import face_normal_near_pick,seam_from_surface_points


def test_two_picks_create_dense_part_frame_seam_on_surface():
    mesh=trimesh.creation.box(extents=(.1,.08,.06))
    seam=seam_from_surface_points(mesh,(-.04,0,.03),(.04,0,.03),.01,.001)
    points=np.asarray([wp.p_part for wp in seam.waypoints])
    normals=np.asarray([wp.normal_part for wp in seam.waypoints])
    assert len(seam.waypoints)==9
    assert np.allclose(points[:,2],.03,atol=1e-8)
    assert np.allclose(normals,(0,0,1))
    assert np.allclose(seam.travel_direction_part,(1,0,0))


def test_two_picks_reject_line_that_cuts_through_hole():
    mesh=trimesh.creation.annulus(r_min=.02,r_max=.05,height=.02,sections=32)
    with pytest.raises(ValueError,match="leaves the surface"):
        seam_from_surface_points(mesh,(-.04,0,.01),(.04,0,.01),.005,.004)


def test_corner_picks_use_a_stable_bisector_normal():
    base=trimesh.creation.box(extents=(.2,.04,.02)); base.apply_translation((0,0,.01))
    upright=trimesh.creation.box(extents=(.04,.04,.16)); upright.apply_translation((0,0,.10))
    mesh=trimesh.util.concatenate((base,upright))
    seam=seam_from_surface_points(mesh,(.02,-.015,.02),(.02,.015,.02),.01,.001,
                                  normal_start_part=(0,0,1),normal_end_part=(1,0,0))
    normals=np.asarray([wp.normal_part for wp in seam.waypoints])
    bisector=np.array([1,0,1])/np.sqrt(2)
    assert np.allclose(normals,np.tile(bisector,(len(normals),1)))


def test_smooth_picker_normal_snaps_to_nearest_design_face():
    mesh=trimesh.creation.box(extents=(.1,.08,.06))
    normal=face_normal_near_pick(mesh,(.02,0,.03),(-.25,.3,.92))
    assert np.allclose(normal,(0,0,1))
