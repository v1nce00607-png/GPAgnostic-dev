import sys,json,numpy as np,yaml,trimesh,collections
from pathlib import Path
from scipy.spatial import cKDTree
from grasp_planner.models import Capture,Object
from grasp_planner.geometry_config import GeometryConfig
from grasp_planner.ur_hardware import HardwareSpec,CADGripper
from grasp_planner.geometry_collision import Scene
from grasp_planner.geometry_planner import observed_first_touch
from grasp_planner.pipeline import load_reconstruction
from grasp_planner.object_init import occlusion_filled_solid,characterize
run=Path(sys.argv[1]);sc=sys.argv[2];cfgp=sys.argv[3]
cfg=GeometryConfig.model_validate(json.load(open(cfgp)))
rec=load_reconstruction(run);cap=Capture(f'../data/{sc}',load_objects=False)
from grasp_planner.object_init import initialize_observed_objects,select_targets_by_masks
cfg.mask_vote_near_points=True;cfg.local_support_planes=False
_l,_o,_r=initialize_observed_objects(rec,cfg);rec.labels=_l;_p={x['name']:x['value'] for x in _r['parameters']}
_k,rec.labels,_tr=select_targets_by_masks(Capture(f'../data/{sc}'),rec,_o,cfg,_p['dbscan_eps_m'],_p['solid_lateral_radius_m'],prm=_p)
print('near voted',_tr['instances']['_near_unsegmented_points_voted'],'-> target',_tr['instances']['_near_unsegmented_points_now_target'],{k:v.get('points') for k,v in _tr['instances'].items() if isinstance(v,dict)},flush=True)
oi=json.load(open(run/'object_init.json'));pv={p['name']:p['value'] for p in oi['parameters']}
names={v['object']:k for k,v in oi['target_selection']['instances'].items() if isinstance(v,dict) and 'object' in v}
objs=[]
for i in range(1,int(rec.labels.max())+1):
    pts=rec.points[rec.labels==i];m,_=occlusion_filled_solid(pts,rec.plane,cfg.voxel_m,pv['solid_lateral_radius_m'])
    T,_=characterize(m,pts,rec.plane,cfg.voxel_m,cfg);objs.append(Object(i,f'target_{i:02d}','observed_target',m,T,{},source='observed'))
cap.objects=objs;planes=[trimesh.load(p,force='mesh') for p in sorted(run.glob('obstacle_plane_*.ply'))]
G={}
for f in ('rg2','rg6','2fg7'):
    s=HardwareSpec.model_validate(yaml.safe_load(open(f'configs/grippers/{f}.yaml')));G[s.name]=CADGripper(s)
rows=[r for r in json.load(open(run/'all_candidates.json')) if r['status']=='PASS']
scenes={};obs={};res=collections.defaultdict(collections.Counter);ex=collections.defaultdict(list)
for r in rows:
    o=next(x for x in objs if x.name==r['object_instance'])
    if o.name not in scenes:
        scenes[o.name]=Scene(cap,rec,o,cfg,planes);p=rec.points[rec.labels==o.id];obs[o.name]=(p,cKDTree(p))
    g=G[r['hardware']];M=np.array(r['world_from_mount']);q=r['joint']
    oc=observed_first_touch(g,M,q,*obs[o.name])
    if 'reason' not in oc:
        s=scenes[o.name].closure(g,M,q,g.joint(oc['first_touch_aperture_m']),env_only=True)
        if s['status']!='PASS':oc['reason']='collision closing to observed contact'
    key=(r['hardware'][8:],names[o.name]);res[key][oc.get('reason','PASS')]+=1
    if 'extra_closing_m' in oc:ex[key].append(oc['extra_closing_m']*1e3)
for k in sorted(res):print(f'{k[0]:5s} {k[1]:16s}',dict(res[k]),'extra closing mm p50',np.round(np.median(ex[k]),1) if ex[k] else '-')
