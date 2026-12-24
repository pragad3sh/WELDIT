"""Regenerate the simple torch proxy used by the public demo workcell."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _capsule_between(start, end, radius: float, sections: int = 24) -> trimesh.Trimesh:
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    direction = end - start
    length = float(np.linalg.norm(direction))
    if length <= 1e-9:
        raise ValueError("Torch proxy segment endpoints must be distinct")
    mesh = trimesh.creation.capsule(radius=radius, height=length, count=[sections, sections])
    transform = trimesh.geometry.align_vectors([0.0, 0.0, 1.0], direction / length)
    transform[:3, 3] = 0.5 * (start + end)
    mesh.apply_transform(transform)
    return mesh


def _cylinder_between(start, end, radius: float, sections: int = 32) -> trimesh.Trimesh:
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    direction = end - start
    length = float(np.linalg.norm(direction))
    if length <= 1e-9:
        raise ValueError("Torch proxy cylinder endpoints must be distinct")
    mesh = trimesh.creation.cylinder(radius=radius, height=length, sections=sections)
    transform = trimesh.geometry.align_vectors([0.0, 0.0, 1.0], direction / length)
    transform[:3, 3] = 0.5 * (start + end)
    mesh.apply_transform(transform)
    return mesh


def make_demo_torch() -> Path:
    config = yaml.safe_load((ROOT / "config" / "weldit.yaml").read_text(encoding="utf-8"))
    torch_config = config["torch"]
    proxy = torch_config["demo_mesh"]
    parts = [
        _capsule_between(proxy["handle_start_local_m"], proxy["handle_end_local_m"],
                         float(proxy["handle_radius_m"])),
        _capsule_between(proxy["grip_collar_start_local_m"], proxy["grip_collar_end_local_m"],
                         float(proxy["grip_collar_radius_m"])),
    ]
    centerline = proxy["neck_centerline_local_m"]
    for start, end in zip(centerline, centerline[1:]):
        parts.append(_capsule_between(start, end, float(proxy["neck_radius_m"])))

    axis = np.asarray(torch_config["tcp_axis_body_local"], dtype=float)
    axis /= np.linalg.norm(axis)
    nozzle_end = np.asarray(torch_config["nozzle_end_local_m"], dtype=float)
    nozzle_start = nozzle_end - float(proxy["nozzle_backoff_m"]) * axis
    parts.append(_capsule_between(centerline[-1], nozzle_start, float(proxy["neck_radius_m"])))
    parts.append(_cylinder_between(nozzle_start, nozzle_end, float(proxy["nozzle_radius_m"])))
    collar_start = nozzle_end - float(proxy["nozzle_collar_length_m"]) * axis
    parts.append(_cylinder_between(collar_start, nozzle_end, float(proxy["nozzle_collar_radius_m"])))

    mesh = trimesh.util.concatenate(parts)
    mesh.remove_unreferenced_vertices()
    destination = ROOT / Path(torch_config["mesh_path"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(destination)
    return destination


if __name__ == "__main__":
    output = make_demo_torch()
    print(f"Wrote {output.relative_to(ROOT)}")
