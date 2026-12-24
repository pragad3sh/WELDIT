"""Run the A7 curved-seam and tall-part neighbor-planning checks."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import trimesh
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from weldit.core.path import SeamPath, SeamWaypoint
from weldit.core.scene import PartDesign, PartInstance, Scene, SimulatedWorkpiece, mesh_hash
from weldit.sim.planner import plan_seam
from weldit.sim.scene_builder import build_scene


def make_scene(mesh_path: Path, instances: list[tuple[str, tuple[float, float, float]]]):
    digest = mesh_hash(mesh_path.read_bytes())
    scene = Scene()
    scene.add_design(PartDesign(digest, mesh_path.relative_to(ROOT).as_posix()))
    for instance_id, position in instances:
        T_world_part = np.eye(4)
        T_world_part[:3, 3] = position
        workpiece_id = f"physical_{instance_id}"
        scene.add_workpiece(SimulatedWorkpiece(workpiece_id, digest, T_world_part.tolist()))
        scene.add_instance(PartInstance(instance_id, digest, T_world_part.tolist(),
                                        "manual", None, workpiece_id))
    return scene, digest


def print_metrics(name: str, result) -> None:
    if not result.success:
        print(f"{name}: BLOCKED success=false reason={result.reason} waypoint={result.failed_waypoint}")
        return
    points = result.waypoints
    print(
        f"{name}: success=true waypoints={len(points)} "
        f"work_error_deg={np.rad2deg(max(abs(w.work_angle_error_rad) for w in points)):.6f} "
        f"travel_error_deg={np.rad2deg(max(abs(w.travel_angle_error_rad) for w in points)):.6f} "
        f"ctwd_error_mm={max(w.ctwd_error_m for w in points) * 1000:.6f} "
        f"wire_tip_to_seam_mm={max(w.wire_tip_to_seam_m for w in points) * 1000:.3f} "
        f"contact_tip_to_work_mm={max(w.contact_tip_to_work_m for w in points) * 1000:.3f} "
        f"nozzle_clearance_mm={min(w.nozzle_clearance_m for w in points) * 1000:.3f} "
        f"contacts={sum(len(w.collisions) for w in points)} swept={result.swept_samples} "
        f"joint_margin_rad={min(w.joint_margin_rad for w in points):.6f} "
        f"joint_margin_fraction={min(w.joint_margin_fraction for w in points):.6f} "
        f"manipulability={min(w.manipulability for w in points):.8f} "
        f"max_joint_jump_rad={result.max_joint_jump_rad:.6f} "
        f"plan_s={result.computation_time_s:.6f} "
        f"trajectory_duration_s={result.trajectory[-1]['time_s']:.6f} "
        f"speed_error={result.trajectory_max_speed_error_fraction:.8%} "
        f"path_error_mm={result.trajectory_max_path_error_m * 1000:.6f}"
    )


def run_arc_case(cfg):
    t_path = ROOT / "assets" / "parts" / "t_joint.stl"
    scene, _ = make_scene(t_path, [("arc_t", (-0.29, 0.0, 0.75))])
    model = build_scene(scene)
    instance = scene.instances["arc_t"]
    angles = np.linspace(-np.pi / 6, np.pi / 6, 15)
    arc = SeamPath("a7_arc_on_plate", tuple(
        SeamWaypoint(
            (-0.06 + 0.015 * np.cos(theta), 0.015 * np.sin(theta), 0.02),
            (-np.sin(theta), np.cos(theta), 0.0),
            (0.0, 0.0, 1.0),
        ) for theta in angles
    ), joint_type="corner")
    arc_result = plan_seam(model, arc, instance.T_world_part, cfg["weld"], cfg["planner"])
    return arc_result


def run_tall_case(cfg):
    tall_path = ROOT / "assets" / "parts" / "a7_tall40cm.stl"
    tall_path.parent.mkdir(parents=True, exist_ok=True)
    if not tall_path.exists():
        trimesh.creation.box(extents=(0.30, 0.05, 0.40)).export(tall_path)
    tall_scene, _ = make_scene(tall_path, [
        ("middle", (0.0, 0.0, 0.95)),
        ("neighbor_left", (0.0, -0.15, 0.95)),
        ("neighbor_right", (0.0, 0.15, 0.95)),
    ])
    tall_model = build_scene(tall_scene)
    tall_seam = SeamPath("a7_tall_middle_top", tuple(
        SeamWaypoint((x, 0.0, 0.20), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        for x in np.linspace(-0.025, 0.025, 15)
    ), joint_type="corner")
    tall_result = plan_seam(
        tall_model, tall_seam, tall_scene.instances["middle"].T_world_part,
        cfg["weld"], cfg["planner"]
    )
    return tall_result, tuple(tall_scene.instances)


def main() -> int:
    cfg = yaml.safe_load((ROOT / "config" / "weldit.yaml").read_text(encoding="utf-8"))
    arc_result = run_arc_case(cfg)
    print_metrics("curved arc on T-joint plate", arc_result)
    tall_result, _ = run_tall_case(cfg)
    print_metrics("40 cm tall middle part with 10 cm neighbor gaps", tall_result)
    return 0 if arc_result.success and tall_result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
