import sys,json,numpy as np,yaml,collections
from pathlib import Path
from grasp_planner.models import Capture
from grasp_planner.geometry_config import GeometryConfig
from grasp_planner.ur_hardware import HardwareSpec,CADGripper
from grasp_planner.geometry_collision import Scene
from grasp_planner.geometry_planner import pad_support,pad_support_samples
from grasp_planner.pipeline import load_reconstruction
from grasp_planner.object_init import initialize_observed_objects,select_targets_by_masks
from grasp_planner.cleaning import obstacle_planes
import trimesh
run=Path(sys.argv[1]);sc=sys.argv[2];hwfile=sys.argv[3];nmax=int(sys.argv[4])
cfg=GeometryConfig.model_validate(json.load(open(f'configs/planner_observed_{sc}.yaml')))
rec=load_reconstruction(run)   # saved after selection: labels already = targets
cap=Capture(f'../data/{sc}',load_objects=False)
# rebuild target objects from saved labels (same code path as selection)
from grasp_planner.object_init import occlusion_filled_solid,characterize,plane_frame
from grasp_planner.models import Object
oi=json.load(open(run/'object_init.json'));pv={p['name']:p['value'] for p in oi['parameters']}
objs=[]
for i in range(1,int(rec.labels.max())+1):
    pts=rec.points[rec.labels==i];m,_=occlusion_filled_solid(pts,rec.plane,cfg.voxel_m,pv['solid_lateral_radius_m'])
    T,_=characterize(m,pts,rec.plane,cfg.voxel_m,cfg);objs.append(Object(i,f'target_{i:02d}','observed_target',m,T,{},source='observed'))
cap.objects=objs;planes=[trimesh.load(p,force='mesh') for p in sorted(run.glob('obstacle_plane_*.ply'))]
spec=HardwareSpec.model_validate(yaml.safe_load(open(hwfile)));g=CADGripper(spec)
rows=[r for r in json.load(open(run/'all_candidates.json')) if r['hardware']==spec.name and r['checks']['environment']['status']=='PASS' and r['checks']['target_body']['status']=='FAIL']
rows=rows[:nmax];res=collections.Counter();dw=[]
scenes={};samples={}
for r in rows:
    o=next(x for x in objs if x.name==r['object_instance'])
    if o.name not in scenes:scenes[o.name]=Scene(cap,rec,o,cfg,planes);samples[o.name]=pad_support_samples(o.mesh,cfg.target_penetration_tolerance_m/2)
    sc_=scenes[o.name];c=dict(T=np.array(r['world_from_tcp']),width=r['aperture_m'],contacts=np.array(r['contacts_world_m']))
    n=pad_support(c,g,*samples[o.name])
    if n is None:res['no_support']+=1;continue
    if not(g.width_limits[0]<=n['width']<=g.width_limits[1]):res['width_out_of_range']+=1;continue
    q=g.joint(n['width']);_,tcp,_=g.contact_geometry(q);M=n['T']@np.linalg.inv(tcp)
    t=sc_.target_clear(g.parts(M,q),contacts=n['contacts']);e=sc_.clear(g.parts(M,q))
    res[f"target {t['status']} / env {e['status']}"]+=1;dw.append(n['pad_support']['width_change_m'])
print(spec.name,len(rows),dict(res),'width change mm p10/50/90',np.round(np.percentile(dw,[10,50,90])*1e3,2) if dw else None)
