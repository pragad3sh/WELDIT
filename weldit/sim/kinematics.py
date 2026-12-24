"""UR arm FK, damped-least-squares IK, and MuJoCo contact reporting."""
import numpy as np
import mujoco


def tcp_pose(model, q):
    p,R=site_pose(model,q,"tcp")
    return p,R


def site_pose(model,q,site_name):
    """Return a named site's world position and rotation for a joint vector."""
    data=mujoco.MjData(model); data.qpos[:]=q; mujoco.mj_forward(model,data)
    sid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SITE,site_name)
    if sid<0: raise KeyError(f"MuJoCo site not found: {site_name}")
    return data.site_xpos[sid].copy(),data.site_xmat[sid].reshape(3,3).copy()


def geom_distance(model,q,geom1,geom2,distmax=1.0):
    """Signed MuJoCo distance between two geoms at a joint vector."""
    data=mujoco.MjData(model); data.qpos[:]=q; mujoco.mj_forward(model,data)
    fromto=np.zeros(6,dtype=np.float64)
    return float(mujoco.mj_geomDistance(model,data,int(geom1),int(geom2),float(distmax),fromto))


def solve_ik(model, p_world_tcp, R_world_tcp=None, seed=None, max_iter=250,
             tol=.008, angle_tol=.04):
    data=mujoco.MjData(model); q=np.zeros(model.nq) if seed is None else np.asarray(seed,float).copy()
    sid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SITE,"tcp")
    jacp=np.zeros((3,model.nv)); jacr=np.zeros((3,model.nv))
    for _ in range(max_iter):
        data.qpos[:]=q; mujoco.mj_forward(model,data)
        ep=np.asarray(p_world_tcp)-data.site_xpos[sid]
        mujoco.mj_jacSite(model,data,jacp,jacr,sid)
        if R_world_tcp is None:
            if np.linalg.norm(ep)<tol: return q
            J=jacp[:,:model.nv]; error=ep
        else:
            R_error=np.asarray(R_world_tcp)@data.site_xmat[sid].reshape(3,3).T
            angle=np.arccos(np.clip((np.trace(R_error)-1)/2,-1,1))
            axis=np.array([R_error[2,1]-R_error[1,2],R_error[0,2]-R_error[2,0],R_error[1,0]-R_error[0,1]])
            er=axis*(angle/(2*np.sin(angle))) if angle>1e-7 else axis*.5
            if np.linalg.norm(ep)<tol and np.linalg.norm(er)<angle_tol: return q
            J=np.vstack((jacp,jacr))[:,:model.nv]; error=np.r_[ep,er]
        dq=J.T@np.linalg.solve(J@J.T+0.025**2*np.eye(J.shape[0]),error)
        q+=np.clip(dq,-.15,.15)
    return None


def collision_report(model, q):
    data=mujoco.MjData(model); data.qpos[:]=q; mujoco.mj_forward(model,data)
    mujoco.mj_collision(model,data)
    hits=[]
    for i in range(data.ncon):
        con=data.contact[i]; a=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,con.geom1); b=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,con.geom2)
        a=a or f"geom_{con.geom1}"; b=b or f"geom_{con.geom2}"
        if a.startswith("workpiece_") or b.startswith("workpiece_"):
            part_name=a if a.startswith("workpiece_") else b
            workpiece_id=part_name[len("workpiece_"):].rsplit("_",1)[0]
            instance_id=None
            kind="workpiece"
        elif a.startswith("part_") or b.startswith("part_"):
            part_name=a if a.startswith("part_") else b
            instance_id=part_name[len("part_"):].rsplit("_",1)[0]
            workpiece_id=None
            kind="instance"
        elif "weld_table" in (a,b) or "ground" in (a,b) or a.startswith("table_leg_") or b.startswith("table_leg_"):
            instance_id=None; workpiece_id=None; kind="table"
        else:
            instance_id=None; workpiece_id=None; kind="self"
        hits.append({"kind":kind,"instance_id":instance_id,"workpiece_id":workpiece_id,
                     "geom1":a,"geom2":b,
                     "position_world":tuple(float(value) for value in con.pos),
                     "distance_m":float(con.dist)})
    return hits


