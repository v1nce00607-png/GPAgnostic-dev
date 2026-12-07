"""Baseline audit: FCL penetration depth vs the exact convex penetration depth.

Re-uses the poses of tests/test_opt7_fcl.py::test_scene_verdicts_are_identical_for_every_gate_on_real_grippers.
For every colliding CONVEX link/target pair it reports
  (a) legacy path (world-frame copied mesh) and persistent path (local mesh + pose) depth,
  (b) exact minimum-translation penetration depth from the Minkowski-difference hull,
  (c) intrinsic frame dependence: the same pair expressed in N random rigid frames.
Read-only; prints numbers only.  Usage:  PYTHONPATH=. python scripts/baseline_fcl_depth_audit.py [--frames 30]
"""
import argparse,platform,sys
from pathlib import Path
import numpy as np,fcl,trimesh
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from trimesh.collision import mesh_to_convex
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tests'))
from grasp_planner.ur_hardware import CADGripper,HardwareSpec
from test_opt7_fcl import stub_scene

def exact_pd(A,B):
    """Exact PD of convex hulls A,B: distance from the origin to the boundary of A-B (0 if disjoint)."""
    off=ConvexHull((A[:,None,:]-B[None,:,:]).reshape(-1,3)).equations[:,3]
    return float(np.min(-off)) if np.all(off<0) else 0.0

def fcl_depth(A,B,F):
    """Default trimesh/FCL request (GST_LIBCCD), both bodies in rigid frame F."""
    tf=fcl.Transform(F[:3,:3],F[:3,3])
    res=fcl.CollisionResult();fcl.collide(fcl.CollisionObject(mesh_to_convex(A),tf),fcl.CollisionObject(mesh_to_convex(B),tf),
        fcl.CollisionRequest(num_max_contacts=100000,enable_contact=True),res)
    return max((abs(c.penetration_depth) for c in res.contacts),default=0.)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--frames',type=int,default=30);a=ap.parse_args()
    print('python',platform.python_version(),platform.platform(),'| trimesh',trimesh.__version__)
    rs=np.random.default_rng(123);rows=[]
    for model,name in [('rg2','OnRobot_RG2'),('rg6','OnRobot_RG6'),('2fg7','OnRobot_2FG7')]:
        g=CADGripper(HardwareSpec(model=model,name=name));q=g.joint(float(np.mean(g.width_limits))*.8);_,tcp,_=g.contact_geometry(q)
        rng=np.random.default_rng(11);pts=tcp[:3,3]+rng.uniform(-.1,.1,(8000,3));pts[:,2]=np.abs(pts[:,2])
        ctr=tcp[:3,3]+[0,0,-.01];ext=[g.width(q)+.0004,.012,.05]
        old=stub_scene(ext,ctr,False,pts,'local_pad_witness');new=stub_scene(ext,ctr,True,pts,'local_pad_witness');H=old.target_hull
        for k in range(60):
            M=np.eye(4)
            if k>0:M[:3,3]=rng.uniform(-.012,.012,3);M[:3,:3]=Rotation.from_euler('xyz',rng.uniform(-.2,.2,3)).as_matrix()
            for p in g.parts(M,q,.0005):
                W=p.collision_mesh()
                if not W.is_convex:continue
                ha,wa=old.target.in_collision_single(W,return_data=True);hb,wb=new.target.in_collision_single(p.collision_posed(),return_data=True)
                if not(ha and hb):continue
                ex=exact_pd(W.vertices,H.vertices);da=max(abs(c.depth) for c in wa);db=max(abs(c.depth) for c in wb)
                ds=[]
                for _ in range(a.frames):
                    F=np.eye(4);F[:3,:3]=Rotation.random(random_state=int(rs.integers(1e9))).as_matrix();F[:3,3]=rs.uniform(-.1,.1,3);ds.append(fcl_depth(W,H,F))
                rows.append((ex,da,db,min(ds),max(ds)))
                if abs(da-db)>1e-9:
                    print(f'  {model} k={k:2d} {p.name}: exact {ex*1e3:.6f} mm | legacy {da*1e3:.6f} | persistent {db*1e3:.6f} | legacy-persistent {abs(da-db)*1e6:.3f} um')
    r=np.array(rows);ex,da,db,lo,hi=r.T;sm=ex<=.005
    print(f'convex colliding pairs: {len(r)} (exact PD <= 5 mm: {sm.sum()}), exact PD range {ex.min()*1e3:.4f}-{ex.max()*1e3:.3f} mm')
    for lab,m in (('all',np.ones(len(r),bool)),('PD<=5mm',sm)):
        err=np.r_[da[m]-ex[m],db[m]-ex[m],lo[m]-ex[m],hi[m]-ex[m]];spr=hi[m]-lo[m]
        print(f'[{lab}] FCL-exact error: min {err.min()*1e6:+.3f} um, max {err.max()*1e6:+.1f} um | '
              f'frame spread: median {np.median(spr)*1e6:.3f} p95 {np.percentile(spr,95)*1e6:.3f} max {spr.max()*1e6:.3f} um, '
              f'frame-invariant(<1e-9 m) {np.mean(spr<1e-9):.0%}')

if __name__=='__main__':main()
