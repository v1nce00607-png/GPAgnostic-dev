import sys,json,numpy as np,trimesh
from scipy.spatial import cKDTree
from grasp_planner.models import Capture
from grasp_planner.geometry_config import GeometryConfig
from grasp_planner.pipeline import load_reconstruction
from grasp_planner.object_init import initialize_observed_objects,select_targets_by_masks
run,sc,cfgp=sys.argv[1:4]
cfg=GeometryConfig.model_validate(json.load(open(cfgp)));cfg.local_support_planes=True
rec=load_reconstruction(run);rec.labels,objs,rep=initialize_observed_objects(rec,cfg)
prm={r['name']:r['value'] for r in rep['parameters']};ref=Capture(f'../data/{sc}')
kept,labels,tr=select_targets_by_masks(ref,rec,objs,cfg,prm['dbscan_eps_m'],prm['solid_lateral_radius_m'],prm=prm)
for name,v in tr['instances'].items():
    if not isinstance(v,dict) or 'object' not in v:print(name,v);continue
    o=next(x for x in ref.objects if x.name==name);t=next(x for x in kept if x.name==v['object'])
    q=rec.points[labels==t.id];S=trimesh.sample.sample_surface(o.mesh,60000,seed=0)[0]
    d=cKDTree(S).query(q)[0];dm=cKDTree(trimesh.sample.sample_surface(t.mesh,60000,seed=0)[0]).query(S)[0]
    ls=v.get('local_support_plane');ls={k:(round(x,4) if isinstance(x,float) else x) for k,x in ls.items() if k!='plane'} if ls else None
    print(name,'pts',len(q),'far>5mm',int((d>.005).sum()),'| solid extents mm',np.round(t.mesh.extents*1e3,1),'CAD',np.round(o.mesh.extents*1e3,1),'| support',ls)
