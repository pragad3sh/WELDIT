from pathlib import Path

import numpy as np
import pytest
import trimesh
import yaml

from scripts.eval_design_margin_a8 import run_case
from weldit.core.registration import (
    _collapse_equivalent_pose_indices,
    _exact_mesh_symmetry_group,
)

ROOT=Path(__file__).resolve().parents[1]


def _cfg():
    return yaml.safe_load((ROOT/"config"/"weldit.yaml").read_text(encoding="utf-8"))


@pytest.mark.slow
def test_exact_fixture_symmetry_groups_and_collapse_before_ambiguity():
    cfg=_cfg()["registration"]
    groups={}
    for name in ("t_joint","l_bracket","box_hole"):
        mesh=trimesh.load(ROOT/"assets"/"parts"/f"{name}.stl",force="mesh")
        points,face_ids=trimesh.sample.sample_surface(mesh,12000,seed=17)
        groups[name]=_exact_mesh_symmetry_group(mesh,points,cfg)
    assert len(groups["t_joint"])==2
    assert len(groups["l_bracket"])==1
    assert len(groups["box_hole"])==8
    notched=trimesh.load(ROOT/"assets"/"parts"/"a8_notched_plate.stl",force="mesh")
    notched_samples,_=trimesh.sample.sample_surface(notched,12000,seed=19)
    assert len(_exact_mesh_symmetry_group(notched,notched_samples,cfg))==1

    first=np.eye(4)
    equivalent=first@groups["box_hole"][1]
    distinct=np.eye(4);distinct[0,3]=.03
    representatives,mapping=_collapse_equivalent_pose_indices(
        [first,equivalent,distinct],groups["box_hole"],cfg)
    assert representatives==[0,2]
    assert mapping==[None,0,None]


@pytest.mark.slow
def test_matcher_exposes_ranked_candidates_with_symmetric_equivalence():
    matches,_,_=run_case()
    assert matches and matches[0].candidates
    ranked_lists=[candidate.registration.ranked_pose_candidates for candidate in matches[0].candidates]
    assert all(ranked for ranked in ranked_lists)
    for ranked in ranked_lists:
        assert [item.score for item in ranked]==sorted((item.score for item in ranked),reverse=True)
        assert all(np.asarray(item.T_world_part).shape==(4,4) for item in ranked)
        assert all(0<=item.missing_visible_surface_fraction<=1 for item in ranked)
        assert all(0<=item.scan_empty_space_fraction<=1 for item in ranked)
    assert any(item.has_symmetric_equivalents or item.symmetric_equivalent
               for ranked in ranked_lists for item in ranked)
