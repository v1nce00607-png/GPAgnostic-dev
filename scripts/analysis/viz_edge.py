import sys,json,numpy as np,yaml,trimesh
from pathlib import Path
from scipy.spatial import cKDTree
import plotly.graph_objects as go
from PIL import Image,ImageDraw
from grasp_planner.models import Capture,transform
from grasp_planner.ur_hardware import HardwareSpec,CADGripper
from grasp_planner.pipeline import load_reconstruction
sc=sys.argv[1];out=Path(sys.argv[2]);run=Path(f'../runs/observed_{sc}_k')
rec=load_reconstruction(run);P=rec.points;n=rec.plane[:3];h=P@n+rec.plane[3]
oi=json.load(open(run/'object_init.json'));t={p['name']:p['value'] for p in oi['parameters']}['object_height_threshold_m']
tgt=rec.labels==1;T=cKDTree(P[tgt]);dT=T.query(P,distance_upper_bound=.05)[0]
# failing candidate with the largest sweep: witness + gripper poses
g=CADGripper(HardwareSpec.model_validate(yaml.safe_load(open('configs/grippers/rg2.yaml'))))
rows=[r for r in json.load(open(run/'OnRobot_RG2_candidates.json')) if r['object_instance']=='target_01' and 'sweep' in (r['checks']['closure'].get('observed_closure') or {})]
W=np.array([r['checks']['closure']['observed_closure']['sweep']['environment']['witness_world_m'] for r in rows if 'witness_world_m' in r['checks']['closure']['observed_closure']['sweep'].get('environment',{})])
r=rows[0];oc=r['checks']['closure']['observed_closure'];M=np.array(r['world_from_mount'])
c=P[tgt].mean(0);roi=np.linalg.norm(P-c,axis=1)<.12
edge=(~tgt)&(dT>=.0025)&(dT<=.006)&(h>t)&roi;near=(~tgt)&(dT<.0025)&(h>t)&roi;bg=(~tgt)&roi&~edge&~near
cad=Capture(f'../data/{sc}');m=next(o for o in cad.objects if o.name=='Pliers_001').mesh
fig=go.Figure()
def pts(mask,name,col,size=2):
    Q=P[mask];fig.add_trace(go.Scatter3d(x=Q[:,0],y=Q[:,1],z=Q[:,2],mode='markers',name=f'{name} ({mask.sum()})',marker=dict(size=size,color=col)))
pts(bg&(h<=t),'table / table noise (h<=t)','#c8c8c8',1);pts(bg&(h>t),'other background > t','#8c8c8c',1.5)
pts(tgt&roi,'TOOL points (target)','#1f77b4',2);pts(near,'background < 2.5 mm from tool','#ff9f1c',3);pts(edge,'QUESTIONED: background 2.5-6 mm from tool, h>t','#d62728',4)
fig.add_trace(go.Scatter3d(x=W[:,0],y=W[:,1],z=W[:,2],mode='markers',name=f'closing-sweep collision witnesses ({len(W)})',marker=dict(size=8,color='black',symbol='x')))
fig.add_trace(go.Mesh3d(x=m.vertices[:,0],y=m.vertices[:,1],z=m.vertices[:,2],i=m.faces[:,0],j=m.faces[:,1],k=m.faces[:,2],color='green',opacity=.25,name='annotated CAD (evaluation only)',showlegend=True))
for w,col,lab in [(oc['planned_aperture_m'],'#9467bd','fingertips at PLANNED aperture'),(oc['first_touch_aperture_m'],'#e377c2','fingertips at observed FIRST TOUCH')]:
    for p in g.parts(M,g.joint(w)):
        if 'tip' not in p.name:continue
        mm=p.mesh();fig.add_trace(go.Mesh3d(x=mm.vertices[:,0],y=mm.vertices[:,1],z=mm.vertices[:,2],i=mm.faces[:,0],j=mm.faces[:,1],k=mm.faces[:,2],color=col,opacity=.45,name=lab,showlegend=p.name.startswith('right')))
fig.update_layout(title=f'Scene {sc} - Pliers_001, RG2: what blocks the extra closing (t = {t*1e3:.1f} mm)',scene=dict(aspectmode='data'),legend=dict(itemsizing='constant'))
fig.write_html(out/f'{sc}_pliers001_3d.html',include_plotlyjs=True)
# photo: frame where the questioned points are seen depth-consistently, crop around the tool
Q=P[edge];best=None
for po in cap_poses if False else cad.poses[::2]:
    pc=transform(Q,po['camera_from_world']);z=pc[:,2];x=pc[:,0]/z*cad.K[0,0]+cad.K[0,2];y=pc[:,1]/z*cad.K[1,1]+cad.K[1,2]
    ins=(z>0)&(x>=0)&(x<1280)&(y>=0)&(y<800)
    if best is None or ins.sum()>best[0]:best=(ins.sum(),po)
po=best[1];rgb,depth,mask=cad.frame(po['frame_id'])
def proj(X):
    pc=transform(X,po['camera_from_world']);return np.c_[pc[:,0]/pc[:,2]*cad.K[0,0]+cad.K[0,2],pc[:,1]/pc[:,2]*cad.K[1,1]+cad.K[1,2]]
uvT=proj(P[tgt]);uvE=proj(Q);uvW=proj(W);lo=np.floor(uvT.min(0)-40).clip(0);hi=np.ceil(uvT.max(0)+40);hi=np.minimum(hi,[1279,799])
im=Image.fromarray(rgb).convert('RGB');ov=im.copy();d=ImageDraw.Draw(ov)
iid=next(o['object_id'] for o in json.load(open(f'../data/{sc}/sam6d_scene/annotations.json'))['objects'] if o['instance_name']=='Pliers_001')
from scipy.ndimage import binary_erosion
mk=mask==iid;edgepx=np.argwhere(mk&~binary_erosion(mk))
for yy,xx in edgepx:d.point((xx,yy),fill=(0,255,0))
for u,v in uvE:d.ellipse([u-1.5,v-1.5,u+1.5,v+1.5],fill=(255,0,0))
for u,v in uvW:d.line([u-5,v-5,u+5,v+5],fill=(0,0,0),width=2);d.line([u-5,v+5,u+5,v-5],fill=(0,0,0),width=2)
box=(int(lo[0]),int(lo[1]),int(hi[0]),int(hi[1]));A=im.crop(box);B=ov.crop(box);s=3
A=A.resize((A.width*s,A.height*s),Image.LANCZOS);B=B.resize((B.width*s,B.height*s),Image.NEAREST)
canvas=Image.new('RGB',(A.width,A.height*2+10),'white');canvas.paste(A,(0,0));canvas.paste(B,(0,A.height+10));canvas.save(out/f'{sc}_pliers001_photo.png')
print(sc,'frame',po['frame_id'],'questioned',int(edge.sum()),'witnesses',len(W),'saved')
