"""Convert a user-supplied STEP torch model into a metric STL using OpenCascade."""
from __future__ import annotations
import argparse
from pathlib import Path
import zipfile
import numpy as np
import trimesh
from OCP.STEPControl import STEPControl_Reader
from OCP.IFSelect import IFSelect_RetDone
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_ShapeEnum
from OCP.TopoDS import TopoDS
from OCP.TopLoc import TopLoc_Location
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRep import BRep_Tool


def import_step(source: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True,exist_ok=True)
    if zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as archive:
            step_names=[n for n in archive.namelist() if Path(n).suffix.lower() in {".stp",".step"} and not Path(n).is_absolute() and ".." not in Path(n).parts]
            if len(step_names)!=1: raise ValueError(f"Expected one STEP file in archive, found {len(step_names)}")
            step_path=output_dir/Path(step_names[0]).name
            with archive.open(step_names[0]) as src, step_path.open("wb") as dst:
                while block:=src.read(1024*1024): dst.write(block)
    else:
        step_path=source
    reader=STEPControl_Reader()
    status=reader.ReadFile(str(step_path))
    if status!=IFSelect_RetDone: raise RuntimeError(f"OpenCascade failed to read STEP file (status {status})")
    reader.TransferRoots(); shape=reader.OneShape()
    if shape.IsNull(): raise RuntimeError("STEP file contains no transferable shape")
    # STEP declares millimeters; use a 0.1 mm linear mesh deflection, then convert to meters.
    BRepMesh_IncrementalMesh(shape,0.1,False,0.25,True)
    explorer=TopExp_Explorer(shape,TopAbs_ShapeEnum.TopAbs_FACE)
    vertices=[]; faces=[]
    while explorer.More():
        face=TopoDS.Face(explorer.Current()); location=TopLoc_Location()
        triangulation=BRep_Tool.Triangulation_s(face,location)
        if triangulation is not None:
            offset=len(vertices); transform=location.Transformation()
            for i in range(1,triangulation.NbNodes()+1):
                point=triangulation.Node(i); point.Transform(transform)
                vertices.append([point.X()*0.001,point.Y()*0.001,point.Z()*0.001])
            for i in range(1,triangulation.NbTriangles()+1):
                a,b,c=triangulation.Triangle(i).Get()
                if face.Orientation().name=="TopAbs_REVERSED": b,c=c,b
                faces.append([offset+a-1,offset+b-1,offset+c-1])
        explorer.Next()
    mesh=trimesh.Trimesh(vertices=np.asarray(vertices),faces=np.asarray(faces),process=True)
    if mesh.is_empty or not np.isfinite(mesh.bounds).all(): raise RuntimeError("STEP tessellation produced no valid mesh")
    out=output_dir/"imported_torch.stl"; mesh.export(out)
    extents=mesh.extents
    print(f"faces={len(mesh.faces)} watertight={mesh.is_watertight} bounds_m={mesh.bounds.tolist()} extents_m={extents.tolist()}")
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("source",type=Path); parser.add_argument("--output",type=Path,default=Path(__file__).resolve().parents[1]/"assets"/"torch")
    args=parser.parse_args(); print(import_step(args.source,args.output))
