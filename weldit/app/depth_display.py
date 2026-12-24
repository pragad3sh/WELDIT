"""Map each observed workcell distance to a grayscale shade."""
from __future__ import annotations
import numpy as np


def depth_grayscale(depth_m: np.ndarray, workcell_mask: np.ndarray,
                    margin_m: float) -> tuple[np.ndarray,float,float]:
    if margin_m<=0:
        raise ValueError("Depth display margin must be positive")
    depth=np.asarray(depth_m,float)
    visible=np.asarray(workcell_mask,bool)&np.isfinite(depth)&(depth>0)
    image=np.zeros(depth.shape,dtype=np.uint8)
    if not np.any(visible):
        return image,0.,0.
    near=float(np.min(depth[visible])-margin_m)
    far=float(np.max(depth[visible])+margin_m)
    shade=np.clip((far-depth[visible])/max(far-near,1e-9),0,1)
    image[visible]=np.uint8(np.rint(255*shade))
    return image,near,far
