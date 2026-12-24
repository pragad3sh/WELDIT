"""Import a part design without changing the simulated workpiece."""
from __future__ import annotations

from pathlib import Path
import shutil
import numpy as np
import trimesh

from .scene import PartDesign, mesh_hash


def _step_mesh(source: Path) -> trimesh.Trimesh:
    """Tessellate STEP with OpenCascade. Its transferred coordinates use mm."""
    try:
        from OCP.STEPControl import STEPControl_Reader
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopAbs import TopAbs_ShapeEnum
        from OCP.TopoDS import TopoDS
        from OCP.TopLoc import TopLoc_Location
        from OCP.BRepMesh import BRepMesh_IncrementalMesh
        from OCP.BRep import BRep_Tool
    except ImportError as error:
        raise RuntimeError("STEP import requires cadquery-ocp from requirements-cad.txt") from error
    reader=STEPControl_Reader()
    if reader.ReadFile(str(source))!=IFSelect_RetDone:
        raise ValueError("Could not read the STEP file")
    reader.TransferRoots()
    shape=reader.OneShape()
    if shape.IsNull():
        raise ValueError("STEP file has no usable solid or surface")
    BRepMesh_IncrementalMesh(shape,0.1,False,0.25,True)
    explorer=TopExp_Explorer(shape,TopAbs_ShapeEnum.TopAbs_FACE)
    vertices=[]; faces=[]
    while explorer.More():
        face=TopoDS.Face(explorer.Current())
        location=TopLoc_Location()
        tri=BRep_Tool.Triangulation_s(face,location)
        if tri is not None:
            offset=len(vertices)
            transform=location.Transformation()
            for i in range(1,tri.NbNodes()+1):
                point=tri.Node(i)
                point.Transform(transform)
                vertices.append([point.X()*.001,point.Y()*.001,point.Z()*.001])
            for i in range(1,tri.NbTriangles()+1):
                a,b,c=tri.Triangle(i).Get()
                if face.Orientation().name=="TopAbs_REVERSED":
                    b,c=c,b
                faces.append([offset+a-1,offset+b-1,offset+c-1])
        explorer.Next()
    return trimesh.Trimesh(vertices=np.asarray(vertices),faces=np.asarray(faces),process=True)


def import_part(source: Path, root: Path, units: str="m", min_size_m: float=.05,
                max_size_m: float=.4) -> tuple[PartDesign,np.ndarray]:
    source=Path(source)
    suffix=source.suffix.lower()
    if suffix==".stl":
        if units not in {"m","mm"}:
            raise ValueError("STL units must be m or mm")
        mesh=trimesh.load(source,force="mesh",process=True)
        if units=="mm":
            mesh.apply_scale(.001)
    elif suffix in {".step",".stp"}:
        mesh=_step_mesh(source)
        units="mm"
    else:
        raise ValueError("Supported part files are STL and STEP")
    if mesh.is_empty or not np.isfinite(mesh.bounds).all():
        raise ValueError("Part mesh is empty or invalid")
    extents=np.asarray(mesh.extents,float)
    if max(extents)>max_size_m or max(extents)<min_size_m:
        raise ValueError(f"Part's longest side must be {min_size_m:g}–{max_size_m:g} m")
    mesh_bytes=mesh.export(file_type="stl")
    digest=mesh_hash(mesh_bytes)
    folder=Path(root)/"assets"/"uploads"/digest
    folder.mkdir(parents=True,exist_ok=True)
    mesh_file=folder/"part.stl"
    mesh_file.write_bytes(mesh_bytes)
    if suffix in {".step",".stp"}:
        shutil.copyfile(source,folder/f"source{suffix}")
    design=PartDesign(digest,mesh_file.relative_to(root).as_posix(),units="m",name=source.stem)
    return design,extents
