"""Profile the 15-waypoint T-joint seam used for the A7 planner comparison."""
from pathlib import Path
import cProfile
import pstats
import sys
import yaml
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from weldit.core.path import SeamPath, SeamWaypoint
from weldit.core.scene import PartDesign, PartInstance, Scene, SimulatedWorkpiece, mesh_hash
from weldit.sim.planner import plan_seam
from weldit.sim.scene_builder import build_scene


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "weldit.yaml").read_text(encoding="utf-8"))
    path = ROOT / "assets" / "parts" / "t_joint.stl"
    digest = mesh_hash(path.read_bytes())
    scene = Scene()
    scene.add_design(PartDesign(digest, path.relative_to(ROOT).as_posix()))
    T_world_part = np.eye(4)
    T_world_part[:3, 3] = [-0.50, 0.0, cfg["table"]["height_m"]]
    scene.add_workpiece(SimulatedWorkpiece("physical_profile_t", digest, T_world_part.tolist()))
    instance = PartInstance("profile_t", digest, T_world_part.tolist(),
                            "manual", None, "physical_profile_t")
    scene.add_instance(instance)
    model = build_scene(scene)
    seam = SeamPath("profile_15pt", tuple(
        SeamWaypoint((0.02, y, 0.02), (0, 1, 0), (1, 0, 0), (0, 0, 1))
        for y in np.linspace(-0.018, 0.018, 15)
    ), joint_type="fillet_t")
    profiler = cProfile.Profile()
    result = profiler.runcall(
        plan_seam, model, seam, instance.T_world_part, cfg["weld"], cfg["planner"]
    )
    print(f"plan_success={result.success} plan_time_s={result.computation_time_s:.6f}")
    pstats.Stats(profiler).strip_dirs().sort_stats("cumulative").print_stats(15)


if __name__ == "__main__":
    main()
