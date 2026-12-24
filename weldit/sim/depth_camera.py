"""MuJoCo RGB-D rendering and calibrated world-frame point projection."""
from pathlib import Path
import numpy as np
import mujoco
import yaml
from scipy.spatial import cKDTree


def unproject_depth(model,data,depth,camera_name="depth_top"):
    """Return a world point per depth pixel, with NaN for invalid pixels."""
    height,width=depth.shape
    camera_id=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_CAMERA,camera_name)
    p_world_camera=np.asarray(data.cam_xpos[camera_id],float)
    R_world_camera=np.asarray(data.cam_xmat[camera_id],float).reshape(3,3)
    fovy=np.deg2rad(float(model.cam_fovy[camera_id]))
    fy=height/(2*np.tan(fovy/2)); fx=fy
    vv,uu=np.indices(depth.shape)
    valid=np.isfinite(depth)&(depth>0)
    z=depth[valid]
    p_camera=np.column_stack(((uu[valid]-(width-1)/2)*z/fx,
                              ((height-1)/2-vv[valid])*z/fy,-z))
    points=np.full((*depth.shape,3),np.nan,float)
    points[valid]=p_camera@R_world_camera.T+p_world_camera
    return points


def table_pixel_mask(points_world,cfg,include_table=True):
    table=cfg["table"]
    cx,cy,_=table["center_world_m"]
    sx,sy=table["size_m"]
    margin=cfg["camera"].get("table_crop_margin_m",.02)
    low=table["height_m"]-(.01 if include_table else -cfg["camera"].get("table_plane_margin_m",.005))
    high=table["height_m"]+cfg["parts"]["max_size_m"]+margin
    return (np.abs(points_world[...,0]-cx)<=sx/2+margin)&(np.abs(points_world[...,1]-cy)<=sy/2+margin)&(points_world[...,2]>=low)&(points_world[...,2]<=high)


def _capture_view(renderer, model, data, cfg, camera_name, camera_position, seed):
    option=mujoco.MjvOption()
    option.geomgroup[:]=[1,1,1,0,0,0]
    if cfg["camera"].get("exclude_robot_from_point_cloud",True):
        option.geomgroup[1]=0
    renderer.update_scene(data,camera=camera_name,scene_option=option)
    rgb=renderer.render().copy()
    renderer.enable_depth_rendering()
    renderer.update_scene(data,camera=camera_name,scene_option=option)
    depth=renderer.render().copy()
    renderer.disable_depth_rendering()
    all_world=unproject_depth(model,data,depth,camera_name)
    points=np.asarray(all_world[table_pixel_mask(all_world,cfg,include_table=False)],float)
    camera_cfg=cfg["camera"]
    noise=float(camera_cfg.get("noise_std_m",0.0))
    distance_factor=float(camera_cfg.get("noise_distance_factor",0.0))
    dropout=float(camera_cfg.get("dropout_probability",0.0))
    rng=np.random.default_rng(seed)
    if noise or distance_factor:
        distance=np.linalg.norm(points-np.asarray(camera_position,float),axis=1)
        points+=rng.normal(0,(noise+distance_factor*distance)[:,None],points.shape)
    if dropout:
        points=points[rng.random(len(points))>=dropout]
    return rgb,depth,points


def capture_rgbd(model, data, config_path=None, seed=0, camera_view="primary"):
    """Capture one view or fuse primary and fixed second-view points in world coordinates.

    For ``fused``, RGB and depth remain the primary image; the point array is the
    concatenation of the two independently unprojected and noise-processed views.
    """
    if camera_view not in {"primary","second","fused"}:
        raise ValueError("camera_view must be primary, second, or fused")
    root=Path(__file__).resolve().parents[2]
    cfg=yaml.safe_load((config_path or root/"config"/"weldit.yaml").read_text(encoding="utf-8"))
    width,height=cfg["camera"]["resolution"]
    renderer=mujoco.Renderer(model,height=height,width=width)
    if camera_view in {"second","fused"} and "second_view" not in cfg["camera"]:
        renderer.close()
        raise ValueError("camera.second_view must be configured for second/fused capture")
    if camera_view=="second":
        second=cfg["camera"]["second_view"]
        rgb,depth,points_world=_capture_view(renderer,model,data,cfg,"depth_second",second["position_world_m"],seed)
    else:
        rgb,depth,points_world=_capture_view(renderer,model,data,cfg,"depth_top",cfg["camera"]["position_world_m"],seed)
        if camera_view=="fused":
            second=cfg["camera"]["second_view"]
            _,_,points_second=_capture_view(renderer,model,data,cfg,"depth_second",second["position_world_m"],seed+1)
            points_world=np.concatenate((points_world,points_second),axis=0)
    renderer.close()
    return rgb,depth,points_world


def render_depth_cloud(model, data, config_path=None, seed=0, camera_view="primary"):
    _,depth,points_world=capture_rgbd(model,data,config_path,seed,camera_view)
    return points_world,depth


def cluster_points(points_world, min_height_m=.005, eps_m=.035, min_samples=8):
    points=np.asarray(points_world)
    points=points[points[:,2]>min_height_m]
    if not len(points): return []
    tree=cKDTree(points); visited=np.zeros(len(points),bool); groups=[]
    for start in range(len(points)):
        if visited[start]: continue
        pending=[start]; visited[start]=True; component=[]
        while pending:
            i=pending.pop(); component.append(i)
            neighbors=tree.query_ball_point(points[i],eps_m)
            for j in neighbors:
                if not visited[j]: visited[j]=True; pending.append(j)
        if len(component)>=min_samples: groups.append(points[component])
    return groups
