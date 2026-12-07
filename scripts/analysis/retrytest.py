import sys,json,numpy as np,yaml,trimesh
from pathlib import Path
from grasp_planner.models import Capture,Object
from grasp_planner.geometry_config import GeometryConfig
from grasp_planner.ur_hardware import HardwareSpec,CADGripper
from grasp_planner.geometry_collision import Scene
from grasp_planner.geometry_planner import select,generate
from grasp_planner.pipeline import load_reconstruction
from grasp_planner.object_init import occlusion_filled_solid,characterize
run=Path(sys.argv[1]);sc=sys.argv[2];hw=sys.argv[3];tgt=sys.argv[4]
cfg=GeometryConfig.model_validate(json.load(open(f'configs/planner_observed_{sc}.yaml')))
cfg.local_support_planes=False;cfg.pad_support_contacts=True;cfg.bounded_screen_retry=True
rec=load_reconstruction(run);cap=Capture(f'../data/{sc}',load_objects=False)
pv={p['name']:p['value'] for p in json.load(open(run/'object_init.json'))['parameters']};objs=[]
for i in range(1,int(rec.labels.max())+1):
    pts=rec.points[rec.labels==i];m,_=occlusion_filled_solid(pts,rec.plane,cfg.voxel_m,pv['solid_lateral_radius_m'])
    T,_=characterize(m,pts,rec.plane,cfg.voxel_m,cfg);objs.append(Object(i,f'target_{i:02d}','observed_target',m,T,{},source='observed'))
cap.objects=objs;planes=[trimesh.load(p,force='mesh') for p in sorted(run.glob('obstacle_plane_*.ply'))]
g=CADGripper(HardwareSpec.model_validate(yaml.safe_load(open(hw))));o=next(x for x in objs if x.name==tgt)
pool,_=generate(o,rec.plane[:3],cfg);scene=Scene(cap,rec,o,cfg,planes)
chosen,audit=select(pool,g,cfg,scene,progress=lambda m:print(m,flush=True) if ('retry' in m or m.endswith('/'+str(1200)) or 'start' in m) else None)
print({k:audit.get(k) for k in ('eligible_before_diversity','screened','screened_joint_pass','retry_extra_screened','retry_batches','retry_exhausted_pool','evaluated')})
