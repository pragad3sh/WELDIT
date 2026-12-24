"""Generate simple welded-part fixtures in STL format."""
from pathlib import Path
import trimesh

OUT = Path(__file__).resolve().parents[1] / "assets" / "parts"


def box(extents, center):
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation(center)
    return mesh


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # T: base plate and centered upright, fused into a watertight surface.
    t = trimesh.util.concatenate([box([.20, .04, .02], [0,0,.01]), box([.04,.04,.16],[0,0,.10])])
    l = trimesh.util.concatenate([box([.18,.04,.02],[0,0,.01]), box([.02,.04,.16],[-.08,0,.10])])
    # Box with a through-hole along Z.
    outer = trimesh.creation.box([.16,.16,.10])
    inner = trimesh.creation.cylinder(radius=.035, height=.12, sections=48)
    try:
        import open3d as o3d
        def to_o3d(mesh):
            legacy = o3d.geometry.TriangleMesh()
            legacy.vertices = o3d.utility.Vector3dVector(mesh.vertices)
            legacy.triangles = o3d.utility.Vector3iVector(mesh.faces)
            return o3d.t.geometry.TriangleMesh.from_legacy(legacy)
        outer_o3d = to_o3d(outer)
        inner_o3d = to_o3d(inner)
        result = outer_o3d.boolean_difference(inner_o3d)
        legacy_result = result.to_legacy()
        hole = trimesh.Trimesh(vertices=legacy_result.vertices, faces=legacy_result.triangles, process=True)
    except (ImportError, RuntimeError, ValueError) as exc:
        raise RuntimeError("Open3D boolean difference failed; refusing to write a false hole fixture") from exc
    for name, mesh in (("t_joint",t),("l_bracket",l),("box_hole",hole)):
        mesh.export(OUT / f"{name}.stl")


if __name__ == "__main__": main()
