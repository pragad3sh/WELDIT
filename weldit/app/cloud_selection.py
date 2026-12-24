"""Associate top-down camera point clusters with known scene instances."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
import trimesh

from weldit.sim.depth_camera import cluster_points
from .demo_scene import ROOT


@dataclass(frozen=True)
class PointCloudPart:
    instance_id: str | None
    points_world: np.ndarray


def detect_point_cloud_parts(points_world,scene,camera_config):
    """Cluster camera points and match clusters to designs without rescaling."""
    clusters=cluster_points(points_world,
        min_height_m=camera_config["selection_min_height_m"],
        eps_m=camera_config["selection_cluster_eps_m"],
        min_samples=camera_config["selection_min_samples"])
    if not clusters: return []
    instance_ids=list(scene.instances)
    expected=[]
    for instance_id in instance_ids:
        instance=scene.instances[instance_id]
        design=scene.designs[instance.design_hash]
        mesh=trimesh.load(ROOT/design.mesh_path,force="mesh",process=False)
        p_part_center=mesh.bounds.mean(axis=0)
        T_world_part=np.asarray(instance.T_world_part,float)
        expected.append(T_world_part[:3,:3]@p_part_center+T_world_part[:3,3])
    cost=np.empty((len(clusters),len(instance_ids)),float)
    for cluster_index,cluster in enumerate(clusters):
        centroid_world=np.mean(cluster,axis=0)
        cost[cluster_index]=[np.linalg.norm(centroid_world[:2]-center[:2]) for center in expected]
    rows,cols=linear_sum_assignment(cost)
    matched={int(row):int(col) for row,col in zip(rows,cols)}
    max_dist=float(camera_config["selection_match_max_distance_m"])
    result=[]
    for index,cluster in enumerate(clusters):
        col=matched.get(index)
        instance_id=instance_ids[col] if col is not None and cost[index,col]<=max_dist else None
        result.append(PointCloudPart(instance_id,np.asarray(cluster,float)))
    return result
