"""Rigid six degree of freedom registration with partial point cloud support."""
from __future__ import annotations
from dataclasses import dataclass,field
import hashlib
from threading import RLock
import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial import cKDTree
from itertools import permutations,product
from scipy.spatial.transform import Rotation


@dataclass
class RegistrationResult:
    status: str
    reason: str
    T_world_part: np.ndarray | None
    rmse_m: float
    extent_error_m: float
    alternative_yaw_deg: float | None = None
    alternative_T_world_part: np.ndarray | None = None
    candidate_poses: list[np.ndarray] = field(default_factory=list)
    overlap_fraction: float = 0.0
    model_support_fraction: float = 0.0
    missing_visible_surface_fraction: float = 1.0
    scan_empty_space_fraction: float = 1.0
    identity_score: float = 0.0
    candidate_pose_scores: list[float] = field(default_factory=list)
    candidate_pose_missing_fractions: list[float] = field(default_factory=list)
    candidate_pose_empty_fractions: list[float] = field(default_factory=list)
    ranked_pose_candidates: list["RankedPoseCandidate"] = field(default_factory=list)


@dataclass
class RankedPoseCandidate:
    T_world_part: np.ndarray
    score: float
    missing_visible_surface_fraction: float
    scan_empty_space_fraction: float
    symmetric_equivalent: bool = False
    symmetric_equivalent_of: int | None = None
    has_symmetric_equivalents: bool = False


@dataclass
class DesignMatchCandidate:
    design_id: str
    score: float
    registration: RegistrationResult


@dataclass
class ScanClusterMatch:
    cluster_index: int
    status: str
    design_id: str | None
    registration: RegistrationResult | None
    score_margin: float
    candidates: list[DesignMatchCandidate] = field(default_factory=list)
    reason: str = ""


_RAYCAST_SCENES: dict[str, o3d.t.geometry.RaycastingScene] = {}
_RAYCAST_LOCK = RLock()


def _cloud(points):
    cloud=o3d.geometry.PointCloud()
    cloud.points=o3d.utility.Vector3dVector(np.asarray(points,float))
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=.04,max_nn=40))
    cloud.orient_normals_towards_camera_location(np.asarray([0.,0.,2.]))
    return cloud


def _basis(points):
    centered=points-np.mean(points,axis=0)
    _,vectors=np.linalg.eigh(centered.T@centered)
    basis=vectors[:,::-1]
    if np.linalg.det(basis)<0: basis[:,-1]*=-1
    return basis


def _pca_candidates(model_points,observed_points):
    model_basis=_basis(model_points)
    scan_basis=_basis(observed_points)
    for order in permutations(range(3)):
        for signs in product((-1.,1.),repeat=3):
            P=np.eye(3)[:,order]*np.asarray(signs)
            if np.linalg.det(P)<0: continue
            R_model_scan=model_basis@P@scan_basis.T
            t_model_scan=np.mean(model_points,axis=0)-R_model_scan@np.mean(observed_points,axis=0)
            T=np.eye(4); T[:3,:3]=R_model_scan; T[:3,3]=t_model_scan
            yield T


def _tilted_starts(model_points,observed_points,angles_deg):
    for T in _pca_candidates(model_points,observed_points):
        yield T
        for axis in np.eye(3):
            for magnitude in angles_deg:
                for degrees in (-float(magnitude),float(magnitude)):
                    delta=Rotation.from_rotvec(axis*np.deg2rad(degrees)).as_matrix()
                    candidate=T.copy()
                    candidate[:3,:3]=delta@T[:3,:3]
                    yield candidate


def _random_rotation_starts(model_points,observed_points,count,seed,translation_radius):
    """Global rotation hypotheses for scans whose crop distorts PCA axes."""
    model_mean=np.mean(model_points,axis=0)
    scan_mean=np.mean(observed_points,axis=0)
    rng=np.random.default_rng(int(seed))
    rotations=Rotation.random(int(count),random_state=rng).as_matrix()
    for rotation in rotations:
        T=np.eye(4)
        T[:3,:3]=rotation
        T[:3,3]=model_mean-rotation@scan_mean
        T[:2,3]+=rng.uniform(-translation_radius,translation_radius,2)
        yield T


def _proper_signed_permutation_rotations():
    """The 24 proper cube rotations; a finite exact-symmetry search basis."""
    rotations=[]
    for order in permutations(range(3)):
        for signs in product((-1.,1.),repeat=3):
            R=np.eye(3)[:,order]*np.asarray(signs)
            if np.linalg.det(R)>0.5:
                rotations.append(R)
    return rotations


def _exact_mesh_symmetry_group(mesh, model_points, cfg):
    """Find exact mesh symmetries from vertex correspondence at numeric precision."""
    digest=hashlib.sha256(np.asarray(mesh.vertices,dtype=np.float64).tobytes()+
                          np.asarray(mesh.faces,dtype=np.int32).tobytes()+
                          repr((cfg.get("symmetry_exact_tolerance_m",.005),
                                cfg.get("symmetry_exact_match_fraction",.99))).encode()).hexdigest()
    cached=_EXACT_SYMMETRY_CACHE.get(digest)
    if cached is not None:
        return [value.copy() for value in cached]
    # Surface samples can miss exact tessellation correspondences on a mesh
    # with uneven triangle sizes. Symmetry is a property of the mesh itself,
    # so compare its transformed vertices directly.
    points=np.asarray(mesh.vertices,float)
    tree=cKDTree(points)
    pivot=(np.asarray(mesh.bounds[0])+np.asarray(mesh.bounds[1]))*.5
    tolerance=float(cfg.get("symmetry_exact_tolerance_m",.005))
    fraction=float(cfg.get("symmetry_exact_match_fraction",.985))
    group=[]
    for R in _proper_signed_permutation_rotations():
        S=np.eye(4);S[:3,:3]=R;S[:3,3]=pivot-R@pivot
        transformed=(R@points.T).T+S[:3,3]
        distance,_=tree.query(transformed,k=1)
        if np.mean(distance<=tolerance)>=fraction:
            group.append(S)
    if not group:
        group=[np.eye(4)]
    if not any(np.allclose(value,np.eye(4),atol=1e-8) for value in group):
        group.insert(0,np.eye(4))
    _EXACT_SYMMETRY_CACHE[digest]=[value.copy() for value in group]
    return group


_EXACT_SYMMETRY_CACHE: dict[str,list[np.ndarray]]={}


def _pose_equivalent_index(T_world_part, representatives, symmetry_group, cfg):
    translation_tol=float(cfg.get("symmetry_pose_translation_tolerance_m",.005))
    angle_tol=float(cfg.get("symmetry_pose_rotation_tolerance_deg",3.0))
    for index,T_reference in enumerate(representatives):
        T_reference_candidate=np.linalg.inv(T_reference)@T_world_part
        for S in symmetry_group:
            delta=T_reference_candidate[:3,:3]@S[:3,:3].T
            angle=float(np.rad2deg(np.arccos(np.clip((np.trace(delta)-1)/2,-1,1))))
            if (np.linalg.norm(T_reference_candidate[:3,3]-S[:3,3])<=translation_tol and
                    angle<=angle_tol):
                return index
    return None


def _collapse_equivalent_pose_indices(poses, symmetry_group, cfg):
    representatives=[];representative_indices=[];mapping=[]
    for index,pose in enumerate(poses):
        equivalent_to=_pose_equivalent_index(pose,representatives,symmetry_group,cfg)
        if equivalent_to is None:
            mapping.append(None);representatives.append(pose);representative_indices.append(index)
        else:
            mapping.append(representative_indices[equivalent_to])
    return representative_indices,mapping


def _camera_visible_support(points_world, normals_world, depth_image, camera_pos,
                            R_world_camera, fovy, tolerance, coverage_mask=None):
    """Compare front-facing CAD samples with the actual camera depth z-buffer.

    CAD samples behind a nearer measured surface are occluded and do not count
    against the model. Samples in front of the measured surface or on empty
    pixels count as visible but unsupported.
    """
    height, width = depth_image.shape
    toward_camera = camera_pos - points_world
    facing = np.einsum("ij,ij->i", normals_world, toward_camera) > 0
    p_camera = (points_world - camera_pos) @ R_world_camera
    z = -p_camera[:, 2]
    fovy_rad = np.deg2rad(float(fovy))
    fy = height / (2 * np.tan(fovy_rad / 2))
    fx = fy
    u = np.rint((width - 1) / 2 + fx * p_camera[:, 0] / np.maximum(z, 1e-9)).astype(int)
    v = np.rint((height - 1) / 2 - fy * p_camera[:, 1] / np.maximum(z, 1e-9)).astype(int)
    in_frame = facing & (z > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    if not np.any(in_frame):
        return 0.0
    indices = np.flatnonzero(in_frame)
    if coverage_mask is not None:
        covered=np.asarray(coverage_mask,dtype=bool)[v[indices],u[indices]]
        indices=indices[covered]
        if not len(indices):
            return 0.0
    measured = depth_image[v[indices], u[indices]]
    valid = np.isfinite(measured) & (measured > 0)
    # A closer surface means this CAD sample is hidden behind it.
    visible = ~valid | (z[indices] <= measured + tolerance)
    indices = indices[visible]
    measured = measured[visible]
    if not len(indices):
        return 0.0
    supported = np.isfinite(measured) & (np.abs(z[indices] - measured) <= tolerance)
    return float(np.mean(supported))


def _raycast_scene(mesh: trimesh.Trimesh):
    vertices=np.ascontiguousarray(mesh.vertices,dtype=np.float32)
    triangles=np.ascontiguousarray(mesh.faces,dtype=np.uint32)
    digest=hashlib.sha256(vertices.tobytes()+triangles.tobytes()).hexdigest()
    with _RAYCAST_LOCK:
        scene=_RAYCAST_SCENES.get(digest)
        if scene is None:
            scene=o3d.t.geometry.RaycastingScene()
            scene.add_triangles(o3d.core.Tensor(vertices),o3d.core.Tensor(triangles))
            _RAYCAST_SCENES[digest]=scene
    return scene


def render_expected_depth(mesh: trimesh.Trimesh, T_world_part: np.ndarray, cfg: dict) -> np.ndarray:
    """CPU z-buffer render of a CAD mesh from the configured camera pose.

    The returned depth is positive camera-forward Z in metres, with NaN for
    pixels where the candidate mesh has no visible surface.
    """
    if "camera_position_world_m" not in cfg or "camera_rotation_world" not in cfg:
        raise ValueError("camera position and rotation are required for a visible-surface render")
    actual_depth=cfg.get("depth_image")
    if actual_depth is not None:
        height,width=np.asarray(actual_depth).shape
    else:
        width,height=map(int,cfg["camera_resolution"])
    fovy=np.deg2rad(float(cfg["camera_fovy_deg"]))
    fy=height/(2*np.tan(fovy/2)); fx=fy
    camera=np.asarray(cfg["camera_position_world_m"],float)
    R_world_camera=np.asarray(cfg["camera_rotation_world"],float).reshape(3,3)
    T=np.asarray(T_world_part,float)

    # Bound ray casting to the projected mesh box, keeping the full camera
    # pixel coordinates so this remains the same z-buffer as the sensor.
    vertices_world=(T[:3,:3]@np.asarray(mesh.vertices,float).T).T+T[:3,3]
    vertices_camera=(vertices_world-camera)@R_world_camera
    vertex_z=-vertices_camera[:,2]
    in_front=vertex_z>1e-4
    if not np.any(in_front): return np.full((height,width),np.nan,float)
    projected_u=(width-1)/2+fx*vertices_camera[in_front,0]/vertex_z[in_front]
    projected_v=(height-1)/2-fy*vertices_camera[in_front,1]/vertex_z[in_front]
    pad=int(cfg.get("surface_render_padding_px",2))
    u0=max(0,int(np.floor(np.min(projected_u)))-pad)
    u1=min(width,int(np.ceil(np.max(projected_u)))+pad+1)
    v0=max(0,int(np.floor(np.min(projected_v)))-pad)
    v1=min(height,int(np.ceil(np.max(projected_v)))+pad+1)
    if u0>=u1 or v0>=v1: return np.full((height,width),np.nan,float)

    vv,uu=np.indices((v1-v0,u1-u0),dtype=np.float32)
    uu+=u0; vv+=v0
    directions_camera=np.stack(((uu-(width-1)/2)/fx,
                                ((height-1)/2-vv)/fy,
                                -np.ones_like(uu)),axis=-1)
    R_part_world=T[:3,:3].T
    camera_origin_part=R_part_world@(camera-T[:3,3])
    R_part_camera=R_part_world@R_world_camera
    directions_part=directions_camera@R_part_camera.T
    rays=np.empty((*directions_part.shape[:2],6),np.float32)
    rays[...,:3]=camera_origin_part.astype(np.float32)
    rays[...,3:]=directions_part.astype(np.float32)
    hit=_raycast_scene(mesh).cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    depth=np.full((height,width),np.nan,float)
    roi=depth[v0:v1,u0:u1]
    roi[np.isfinite(hit)]=hit[np.isfinite(hit)]
    return depth


def _visible_surface_errors(mesh, T_world_part, points_world, cfg):
    """Return missing expected visible surface and scan-in-empty-space fractions."""
    expected_depth=render_expected_depth(mesh,T_world_part,cfg)
    height,width=expected_depth.shape
    expected=np.isfinite(expected_depth)
    coverage=cfg.get("camera_coverage_mask")
    if coverage is not None:
        coverage=np.asarray(coverage,bool)
        if coverage.shape!=(height,width): raise ValueError("camera coverage mask shape differs from depth image")
        expected &= coverage
    tolerance=float(cfg["surface_consistency_tolerance_m"])
    observed_depth=cfg.get("depth_image")
    if observed_depth is not None:
        observed_depth=np.asarray(observed_depth,float)
        if observed_depth.shape!=(height,width): raise ValueError("observed depth shape differs from rendered depth")
        occluded=np.isfinite(observed_depth)&(observed_depth>0)&(observed_depth<expected_depth-tolerance)
        expected &= ~occluded

    p_world=np.asarray(points_world,float)
    camera=np.asarray(cfg["camera_position_world_m"],float)
    R_world_camera=np.asarray(cfg["camera_rotation_world"],float).reshape(3,3)
    p_camera=(p_world-camera)@R_world_camera
    z=-p_camera[:,2]
    fovy=np.deg2rad(float(cfg["camera_fovy_deg"]))
    fy=height/(2*np.tan(fovy/2)); fx=fy
    u=np.rint((width-1)/2+fx*p_camera[:,0]/np.maximum(z,1e-9)).astype(int)
    v=np.rint((height-1)/2-fy*p_camera[:,1]/np.maximum(z,1e-9)).astype(int)
    valid=(z>0)&(u>=0)&(u<width)&(v>=0)&(v<height)
    points_valid=p_world[valid]
    if not np.any(expected) or not len(points_valid): return 1.0,1.0

    vv,uu=np.nonzero(expected)
    expected_z=expected_depth[vv,uu]
    expected_camera=np.column_stack(((uu-(width-1)/2)*expected_z/fx,
                                     ((height-1)/2-vv)*expected_z/fy,-expected_z))
    expected_world=expected_camera@R_world_camera.T+camera
    nearest,_=cKDTree(points_valid).query(expected_world,k=1)
    missing=float(np.mean(nearest>tolerance))

    point_u=u[valid]; point_v=v[valid]; point_z=z[valid]
    best_error=np.full(len(point_z),np.inf,float)
    pixel_radius=int(cfg.get("surface_pixel_radius",1))
    for dv in range(-pixel_radius,pixel_radius+1):
        for du in range(-pixel_radius,pixel_radius+1):
            uu2=point_u+du; vv2=point_v+dv
            inside=(uu2>=0)&(uu2<width)&(vv2>=0)&(vv2<height)
            ix=np.flatnonzero(inside)
            if not len(ix): continue
            predicted=expected_depth[vv2[ix],uu2[ix]]
            finite=np.isfinite(predicted)
            ix=ix[finite]; predicted=predicted[finite]
            best_error[ix]=np.minimum(best_error[ix],np.abs(point_z[ix]-predicted))
    empty=float(np.mean(best_error>tolerance))
    return missing,empty


def _register_component(mesh: trimesh.Trimesh, points_world: np.ndarray,
                        table_z_m: float, cfg: dict) -> RegistrationResult:
    # A tilted part still rests on the table at at least one point.
    points=np.asarray(points_world,float)
    minimum=int(cfg["min_points"])
    if len(points)<minimum:
        return RegistrationResult("NOT_FOUND",f"Only {len(points)} camera points",None,np.inf,np.inf)
    if mesh.is_empty:
        return RegistrationResult("NOT_FOUND","Uploaded mesh is empty",None,np.inf,np.inf)
    voxel=float(cfg["voxel_size_m"])
    sample_count=int(cfg["surface_samples"])
    model_points,face_ids=trimesh.sample.sample_surface(mesh,sample_count,seed=17)
    model_normals=np.asarray(mesh.face_normals)[face_ids]
    source=o3d.geometry.PointCloud()
    source.points=o3d.utility.Vector3dVector(model_points)
    source.normals=o3d.utility.Vector3dVector(model_normals)
    target=_cloud(points)
    source_down=source.voxel_down_sample(voxel)
    target_down=target.voxel_down_sample(voxel)
    if len(source_down.points)<4 or len(target_down.points)<4:
        return RegistrationResult("NOT_FOUND","Too few distinct surface points",None,np.inf,np.inf)
    reg=o3d.pipelines.registration
    hypotheses=[]
    model_center=np.asarray(source_down.points)
    scan_center=np.asarray(target_down.points)
    scan_tree=cKDTree(points)
    camera_pos=np.asarray(cfg["camera_position_world_m"],float)
    depth_image=cfg.get("depth_image")
    R_world_camera=np.asarray(cfg.get("camera_rotation_world",np.eye(3)),float)
    starts=list(_tilted_starts(model_center,scan_center,cfg["tilted_seed_angles_deg"]))
    starts.extend(_random_rotation_starts(model_center,scan_center,
        cfg.get("global_rotation_starts",0),cfg["random_seed"],
        cfg["global_translation_radius_m"]))
    # Rank coarse hypotheses cheaply before expensive point-to-plane ICP. The
    # full cloud support gates below remain the acceptance criteria.
    preselect_tree=cKDTree(model_center)
    preselect_distance=float(cfg["hypothesis_preselect_distance_m"])
    ranked=[]
    for order,T_scan_model in enumerate(starts):
        transformed=(T_scan_model[:3,:3]@scan_center.T).T+T_scan_model[:3,3]
        distances,_=preselect_tree.query(transformed,k=1)
        coarse_score=float(np.mean(distances<=preselect_distance))
        ranked.append((coarse_score,order,T_scan_model))
    ranked.sort(key=lambda item:(-item[0],item[1]))
    # A spatially cropped scan carries an explicit coverage mask; it needs a
    # wider search because crop-induced PCA bias distorts its principal axes.
    # Full scans retain the smaller configured search to avoid weak clutter fits.
    hypothesis_limit=int(cfg["hypothesis_count"])
    if cfg.get("camera_coverage_mask") is not None:
        hypothesis_limit=max(hypothesis_limit,int(cfg.get("partial_scan_hypothesis_count",hypothesis_limit)))
    for _,_,T_scan_model in ranked[:hypothesis_limit]:
        coarse=reg.registration_icp(target_down,source_down,float(cfg["icp_distance_m"]),
            T_scan_model,reg.TransformationEstimationPointToPoint(False),
            reg.ICPConvergenceCriteria(max_iteration=int(cfg["icp_iterations"])))
        refined=reg.registration_icp(target_down,source_down,float(cfg["icp_distance_m"]),
            np.asarray(coarse.transformation),reg.TransformationEstimationPointToPlane(),
            reg.ICPConvergenceCriteria(max_iteration=int(cfg["icp_iterations"])))
        T=np.linalg.inv(np.asarray(refined.transformation))
        rotated_vertices=(T[:3,:3]@np.asarray(mesh.vertices).T).T
        T[2,3]=table_z_m-float(np.min(rotated_vertices[:,2]))
        fitted=(T[:3,:3]@model_points.T).T+T[:3,3]
        distances,_=cKDTree(fitted).query(points,k=1)
        overlap=float(np.count_nonzero(distances<=cfg["overlap_distance_m"])/len(points))
        rmse=float(np.sqrt(np.mean(np.square(distances[distances<=cfg["overlap_distance_m"]] )))) if overlap else np.inf
        world_normals=(T[:3,:3]@model_normals.T).T
        if depth_image is not None:
            model_support=_camera_visible_support(
                fitted,world_normals,np.asarray(depth_image),camera_pos,R_world_camera,
                cfg["camera_fovy_deg"],cfg["overlap_distance_m"],cfg.get("camera_coverage_mask"))
        else:
            to_camera=camera_pos-fitted
            facing=np.einsum("ij,ij->i",world_normals,to_camera)>0
            visible=fitted[facing]
            model_distances,_=scan_tree.query(visible,k=1)
            model_support=float(np.mean(model_distances<=cfg["overlap_distance_m"])) if len(visible) else 0.0
        strong_cloud_match=(overlap>=cfg["strong_overlap_fraction"] and
                            model_support>=cfg["minimum_model_support_for_strong_overlap"])
        bidirectional_match=(overlap>=cfg["minimum_overlap_fraction"] and
                             model_support>=cfg["minimum_visible_model_support"])
        if strong_cloud_match or bidirectional_match:
            hypotheses.append((overlap,rmse,T,model_support))
    hypotheses.sort(key=lambda h:(-h[0],h[1]))
    unique=[]
    for item in hypotheses:
        T=item[2]
        duplicate=False
        for prior in unique:
            delta=T[:3,:3]@prior[2][:3,:3].T
            angle=np.rad2deg(np.arccos(np.clip((np.trace(delta)-1)/2,-1,1)))
            if np.linalg.norm(T[:3,3]-prior[2][:3,3])<cfg["candidate_translation_separation_m"] and angle<cfg["candidate_rotation_separation_deg"]:
                duplicate=True; break
        if not duplicate:
            unique.append(item)
    if not unique:
        return RegistrationResult("NOT_FOUND","No alignment reached the configured 30% cloud support",None,np.inf,np.inf)
    # Render and compare the best distinct poses against the scan's visible
    # surface. Keep all candidate poses that pass both independent checks.
    tolerance=float(cfg["surface_consistency_tolerance_m"])
    max_missing=float(cfg["max_missing_visible_surface_fraction"])
    max_empty=float(cfg["max_scan_empty_space_fraction"])
    checked=[]
    for overlap,rmse,T,model_support in unique:
        missing,empty=_visible_surface_errors(mesh,T,points,cfg)
        score=(float(cfg["design_score_weights"]["observed_overlap"])*overlap+
               float(cfg["design_score_weights"]["model_support"])*model_support+
               float(cfg["design_score_weights"]["visible_surface"])*(1-missing)+
               float(cfg["design_score_weights"]["empty_space_fit"])*(1-empty))
        if missing<=max_missing and empty<=max_empty:
            checked.append((score,overlap,rmse,T,model_support,missing,empty))
    if cfg.get("pose_ranking_mode","composite")=="overlap_first":
        # A6's verified pose selection prioritized observed-cloud fit. Retain
        # the visible-surface score for ambiguity margins and identity ranking.
        checked.sort(key=lambda item:(-item[1],item[2],-item[0]))
    else:
        checked.sort(key=lambda item:(-item[0],item[2]))
    if not checked:
        best=unique[0]
        missing,empty=_visible_surface_errors(mesh,best[2],points,cfg)
        return RegistrationResult("NOT_FOUND",
            f"Visible-surface mismatch (missing={missing:.1%}, empty-space={empty:.1%})",
            None,best[1],0.,overlap_fraction=best[0],model_support_fraction=best[3],
            missing_visible_surface_fraction=missing,scan_empty_space_fraction=empty)
    best=checked[0]
    symmetry_group=_exact_mesh_symmetry_group(mesh,model_points,cfg)
    pose_entries=[(item[0],item[3],item[5],item[6],item[1],item[2]) for item in checked]
    # Add exact-equivalent orientations so the manual candidate view can still
    # show them, while the ambiguity gate below sees one representative only.
    best_T=best[3]
    for S in symmetry_group:
        if np.allclose(S,np.eye(4),atol=1e-8):continue
        T_pose=best_T@S
        missing,empty=_visible_surface_errors(mesh,T_pose,points,cfg)
        if missing<=max_missing and empty<=max_empty:
            pose_entries.append((best[0],T_pose,missing,empty,best[1],best[2]))
    # Drop literal duplicates from ICP plus generated symmetry alternatives.
    deduplicated=[]
    for item in pose_entries:
        if any(np.linalg.norm(item[1][:3,3]-prior[1][:3,3])<1e-5 and
               np.rad2deg(np.arccos(np.clip((np.trace(item[1][:3,:3]@prior[1][:3,:3].T)-1)/2,-1,1)))<.05
               for prior in deduplicated):continue
        deduplicated.append(item)
    pose_entries=deduplicated
    poses=[item[1] for item in pose_entries]
    representative_indices,equivalence_map=_collapse_equivalent_pose_indices(poses,symmetry_group,cfg)
    unique_poses=[poses[index] for index in representative_indices]
    unique_scores=[pose_entries[index][0] for index in representative_indices]
    pose_margin=float(cfg.get("pose_score_margin",0.05))
    ambiguous_pose=_poses_ambiguous(unique_poses,unique_scores,cfg)
    # Expose a score-ranked list while keeping the old primary-first arrays for
    # callers that cycle through alternatives.
    ranked_indices=sorted(range(len(pose_entries)),key=lambda index:(-pose_entries[index][0],index))
    ranked_order={candidate_index:rank for rank,candidate_index in enumerate(ranked_indices)}
    representative_set=set(representative_indices)
    ranked_candidates=[]
    for index in ranked_indices:
        entry=pose_entries[index];equivalent_to=equivalence_map[index]
        representative_index=(index if index in representative_set else equivalent_to)
        has_equivalents=any(mapped==index for mapped in equivalence_map)
        ranked_candidates.append(RankedPoseCandidate(entry[1].copy(),float(entry[0]),float(entry[2]),float(entry[3]),
            symmetric_equivalent=equivalent_to is not None,
            symmetric_equivalent_of=ranked_order.get(representative_index) if equivalent_to is not None else None,
            has_symmetric_equivalents=has_equivalents))
    pose_scores=[item[0] for item in pose_entries]
    pose_missing=[item[2] for item in pose_entries]
    pose_empty=[item[3] for item in pose_entries]
    pose_margin=float(cfg.get("pose_score_margin",0.05))
    # Exact shape symmetries are handled by the existing manual alternatives;
    # ambiguity gating is for distinct, non-equivalent fits.
    status="AMBIGUOUS_POSE" if ambiguous_pose else "FOUND"
    reason=f"{best[1]*100:.1f}% of observed cloud aligns"
    if ambiguous_pose:
        reason+=f" · pose alternatives within {pose_margin:.3f} score"
    elif len(unique_poses)>1:
        reason+=f" · {len(unique_poses)} distinct plausible orientations"
    return RegistrationResult(status,reason,best[3],best[2],0.,
        candidate_poses=poses,overlap_fraction=best[1],model_support_fraction=best[4],
        missing_visible_surface_fraction=best[5],scan_empty_space_fraction=best[6],
        identity_score=best[0],candidate_pose_scores=pose_scores,
        candidate_pose_missing_fractions=pose_missing,candidate_pose_empty_fractions=pose_empty,
        ranked_pose_candidates=ranked_candidates)


def _cloud_components(points_world,eps_m,min_points):
    points=np.asarray(points_world,float)
    tree=cKDTree(points)
    visited=np.zeros(len(points),dtype=bool)
    components=[]
    for start in range(len(points)):
        if visited[start]:
            continue
        visited[start]=True
        pending=[start]
        members=[]
        while pending:
            index=pending.pop()
            members.append(index)
            neighbors=tree.query_ball_point(points[index],float(eps_m))
            for neighbor in neighbors:
                if not visited[neighbor]:
                    visited[neighbor]=True
                    pending.append(neighbor)
        if len(members)>=int(min_points):
            components.append(points[members])
    return components


def _poses_ambiguous(poses, scores, cfg, equivalent_transforms=()):
    translation_gate=float(cfg.get("pose_translation_separation_m",0.015))
    rotation_gate=float(cfg.get("pose_rotation_separation_deg",12.0))
    score_margin=float(cfg.get("pose_score_margin",0.05))
    for first in range(len(poses)):
        for second in range(first+1,len(poses)):
            delta=poses[second][:3,:3]@poses[first][:3,:3].T
            angle=float(np.rad2deg(np.arccos(np.clip((np.trace(delta)-1)/2,-1,1))))
            translation=float(np.linalg.norm(poses[second][:3,3]-poses[first][:3,3]))
            T_first_second=np.linalg.inv(poses[first])@poses[second]
            equivalent=False
            for T_equivalent in equivalent_transforms:
                relative=T_first_second[:3,:3]@T_equivalent[:3,:3].T
                relative_angle=float(np.rad2deg(np.arccos(np.clip((np.trace(relative)-1)/2,-1,1))))
                if (np.linalg.norm(T_first_second[:3,3]-T_equivalent[:3,3])<0.005 and
                        relative_angle<3.0):
                    equivalent=True;break
            if equivalent: continue
            if ((translation>translation_gate or angle>rotation_gate) and
                    abs(float(scores[first])-float(scores[second]))<=score_margin):
                return True
    return False


def register_part(mesh: trimesh.Trimesh, points_world: np.ndarray,
                  table_z_m: float, cfg: dict) -> RegistrationResult:
    """Match each spatial cloud component independently; clutter cannot swamp a part fit."""
    points=np.asarray(points_world,float)
    components=_cloud_components(points,cfg["cluster_eps_m"],cfg["min_points"])
    if not components:
        return RegistrationResult("NOT_FOUND","No cloud component has enough points",None,np.inf,np.inf)
    results=[]
    for index,component in enumerate(components):
        result=_register_component(mesh,component,table_z_m,cfg)
        if result.status in {"FOUND","AMBIGUOUS_POSE"} and len(components)>1 and result.overlap_fraction < cfg["multi_cluster_min_overlap_fraction"]:
            continue
        if result.status in {"FOUND","AMBIGUOUS_POSE"}:
            result.reason=f"Cloud cluster {index+1}/{len(components)} · {result.reason}"
            results.append(result)
    if not results:
        return RegistrationResult("NOT_FOUND","No cloud cluster met the fit threshold",None,np.inf,np.inf)
    results.sort(key=lambda result:(-result.model_support_fraction,
                                    -result.overlap_fraction,result.rmse_m))
    return results[0]


def _rank_design_candidates(candidates: list[DesignMatchCandidate], cfg: dict,
                            cluster_index: int) -> ScanClusterMatch:
    candidates.sort(key=lambda item:(-item.score,item.registration.rmse_m))
    if not candidates:
        return ScanClusterMatch(cluster_index,"NOT_FOUND",None,None,0.,[],
                                "No design passed registration and visible-surface checks")
    best=candidates[0]
    second_score=candidates[1].score if len(candidates)>1 else 0.0
    margin=float(best.score-second_score)
    required=float(cfg["design_score_margin"])
    if margin<required:
        return ScanClusterMatch(cluster_index,"AMBIGUOUS",None,best.registration,margin,
            candidates,f"Top design scores differ by {margin:.3f}; required margin is {required:.3f}")
    if best.registration.status=="AMBIGUOUS_POSE":
        return ScanClusterMatch(cluster_index,"AMBIGUOUS_POSE",best.design_id,best.registration,margin,
            candidates,f"Design is identified, but pose alternatives are within the configured margin")
    return ScanClusterMatch(cluster_index,"FOUND",best.design_id,best.registration,margin,
        candidates,f"Best design score exceeds the runner-up by {margin:.3f}")


def match_all_designs(meshes_by_design: dict[str,trimesh.Trimesh], points_world: np.ndarray,
                      table_z_m: float, cfg: dict) -> list[ScanClusterMatch]:
    """Match every scan cluster against every design, then apply the score margin.

    Results are per scan cluster so multiple instances and unknown clusters can
    be handled independently by callers. A close best/runner-up is AMBIGUOUS.
    """
    if not meshes_by_design:
        raise ValueError("at least one design mesh is required")
    points=np.asarray(points_world,float)
    components=_cloud_components(points,cfg["cluster_eps_m"],cfg["min_points"])
    output=[]
    for cluster_index,component in enumerate(components):
        candidates=[]
        for design_id,mesh in meshes_by_design.items():
            result=_register_component(mesh,component,table_z_m,cfg)
            if result.status not in {"FOUND","AMBIGUOUS_POSE"}: continue
            if len(components)>1 and result.overlap_fraction<cfg["multi_cluster_min_overlap_fraction"]:
                continue
            candidates.append(DesignMatchCandidate(design_id,result.identity_score,result))
        output.append(_rank_design_candidates(candidates,cfg,cluster_index))
    if not output:
        output.append(ScanClusterMatch(0,"NOT_FOUND",None,None,0.,[],
                                       "No scan cluster had enough points"))
    return output


def match_scene_designs(scene, meshes_by_design: dict[str,trimesh.Trimesh],
                        points_world: np.ndarray, table_z_m: float,
                        cfg: dict) -> list[ScanClusterMatch]:
    """Match against every PartDesign in a core Scene using caller-loaded meshes."""
    expected=set(scene.designs)
    supplied=set(meshes_by_design)
    if expected!=supplied:
        raise ValueError(f"mesh catalog must cover the Scene designs (missing={expected-supplied}, extra={supplied-expected})")
    return match_all_designs(meshes_by_design,points_world,table_z_m,cfg)
