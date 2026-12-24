import json
from pathlib import Path
import numpy as np
from weldit.core.path import SeamPath,SeamWaypoint
from weldit.core.scene import Scene,PartDesign,PartInstance
from weldit.core.transforms import transform_from_rpy_translation


def test_seam_json_round_trip_and_legacy_waypoint_migration(tmp_path):
    seam=SeamPath('root',(
        SeamWaypoint((0,0,0),(0,1,0),(1,0,0),(0,0,1)),
        SeamWaypoint((0,1,0),(0,1,0),(1,0,0),(0,0,1))),
        joint_type='fillet_t',parameters={'ctwd_m':.031,'speed_m_s':.004},travel_direction='drag',enabled=True,
        layer='root')
    loaded=SeamPath.from_dict(json.loads(json.dumps(seam.to_dict())))
    assert loaded.layer == seam.layer
    assert loaded==seam
    legacy=SeamPath.from_dict({'id':'old','waypoints':[{'p_part':[0,0,0],'normal_part':[0,0,1]},{'p_part':[0,1,0],'normal_part':[0,0,1]}]})
    assert legacy.joint_type=='fillet_t' and legacy.waypoints[0].normal_part==(0.0,0.0,1.0)


def test_seam_transforms_through_two_instances_and_scene_json(tmp_path):
    seam=SeamPath('joint',(
        SeamWaypoint((.1,0,0),(0,1,0),(1,0,0),(0,0,1)),
        SeamWaypoint((.1,1,0),(0,1,0),(1,0,0),(0,0,1))))
    design=PartDesign('h','part.stl',weld_paths=[seam])
    scene=Scene();scene.add_design(design)
    Ta=transform_from_rpy_translation((1,0,0),(0,0,0));Tb=transform_from_rpy_translation((0,2,0),(0,0,np.pi/2))
    scene.add_instance(PartInstance('a','h',Ta.tolist()));scene.add_instance(PartInstance('b','h',Tb.tolist()))
    path=tmp_path/'scene.json';scene.save(path);loaded=Scene.load(path)
    a=loaded.instance_paths_in_world('a')[0];b=loaded.instance_paths_in_world('b')[0]
    assert np.allclose(a.waypoints[0].p_part,[1.1,0,0])
    assert np.allclose(b.waypoints[0].p_part,[0,2.1,0])
    assert not np.allclose(a.waypoints[0].p_part,b.waypoints[0].p_part)
    assert np.allclose(b.waypoints[0].tangent_part,[-1,0,0])


def test_t_joint_bisector_and_per_path_parameter_overrides():
    waypoint=SeamWaypoint((0,0,0),(0,1,0),(1,0,0),(0,0,1))
    assert np.allclose(waypoint.bisector_part,[2**-.5,0,2**-.5])
    seam=SeamPath('override',(waypoint,SeamWaypoint((0,1,0),(0,1,0),(1,0,0),(0,0,1))),
                  parameters={'work_angle_deg':12,'ctwd_m':.03})
    effective=seam.effective_parameters({'work_angle_deg':0,'travel_angle_deg':0,'ctwd_m':.025,'speed_m_s':.005})
    assert effective=={'work_angle_deg':12,'travel_angle_deg':0,'ctwd_m':.03,'speed_m_s':.005}


