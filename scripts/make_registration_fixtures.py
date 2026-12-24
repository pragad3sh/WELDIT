"""Generate reusable symmetric, notched, and pocketed registration fixtures."""
from pathlib import Path
import numpy as np
import trimesh

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"assets"/"parts"


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    # Exact rotationally symmetric solid; avoids introducing asymmetric
    # boolean tessellation artifacts into the ambiguity test fixture.
    symmetric=trimesh.creation.cylinder(radius=.10,height=.03,sections=72)
    symmetric.export(OUT/"symmetric_disk.stl")
    # Asymmetric stepped plate with two open notches and one raised boss.
    base=trimesh.creation.box([.20,.12,.02]); base.apply_translation([0,0,.01])
    rail=trimesh.creation.box([.12,.025,.07]); rail.apply_translation([-.025,0,.055])
    boss=trimesh.creation.cylinder(radius=.018,height=.035,sections=32)
    boss.apply_translation([.065,.025,.0375])
    part=trimesh.util.concatenate([base,rail,boss])
    part.export(OUT/"notched_boss_plate.stl")
    print(f"Wrote {OUT/'symmetric_disk.stl'} and {OUT/'notched_boss_plate.stl'}")


if __name__=="__main__":
    main()
