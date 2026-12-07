import sys,json,numpy as np,yaml,collections
from grasp_planner.models import Capture
from grasp_planner.ur_hardware import HardwareSpec,CADGripper
from grasp_planner.geometry_planner import pad_support,pad_support_samples
run,sc=sys.argv[1:3];cap=Capture(f'../data/{sc}')
oi=json.load(open(run+'/object_init.json'));names={v['object']:k for k,v in oi['target_selection']['instances'].items() if isinstance(v,dict) and 'object' in v}
G={}
for f in ('rg2','rg6','2fg7'):
    s=HardwareSpec.model_validate(yaml.safe_load(open(f'configs/grippers/{f}.yaml')));G[s.name]=CADGripper(s)
S={o.name:pad_support_samples(o.mesh,.0005) for o in cap.objects}
rows=[r for r in json.load(open(run+'/all_candidates.json')) if r['status']=='PASS']
out=collections.defaultdict(list)
for r in rows:
    g=G[r['hardware']];nm=names[r['object_instance']]
    c=dict(T=np.array(r['world_from_tcp']),width=r['aperture_m'],contacts=np.array(r['contacts_world_m']))
    # the real jaws close from the planned aperture until the pads touch the TRUE tool (CAD, evaluation only)
    n=pad_support(c,g,*S[nm])
    if n is None:out[(r['hardware'][8:],nm)].append(('no CAD under pads',None));continue
    gap=r['aperture_m']-n['width']
    st='holds tool' if (0<=gap and n['width']>=g.width_limits[0]) else ('CAD wider than plan' if gap<0 else 'below min width')
    out[(r['hardware'][8:],nm)].append((st,gap))
print(f"{'gripper':6s} {'tool':16s} PASS | outcome counts | extra closing mm p50/max")
for k in sorted(out):
    v=out[k];g=[x[1]*1e3 for x in v if x[1] is not None]
    print(f'{k[0]:6s} {k[1]:16s} {len(v):4d} | {dict(collections.Counter(x[0] for x in v))} | {np.round(np.median(g),1) if g else "-"} / {np.round(max(g),1) if g else "-"}')
