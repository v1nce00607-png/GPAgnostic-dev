import json,numpy as np,pickle
from reg import load,kabsch
U='/mnt/user-data/uploads/'
rows=json.load(open(U+'all_candidates.json'))
meshes={'Pliers':load(U+'Pliers.stl'),'Rachet':load(U+'Rachet.stl'),'Screwdriver':load(U+'Screwdriver.stl')}
type_of={'Pliers_001':'Pliers','Pliers_002':'Pliers','Rachet_001':'Rachet','Screwdriver_001':'Screwdriver'}
out={}
for inst,ty in type_of.items():
    T=meshes[ty];P=[];Q=[];N=[]
    for r in rows:
        if r['object_instance']!=inst:continue
        c=np.array(r['contacts_world_m']);f=np.array(r['ray_face_ids']);
        for i in range(2):Q.append(c[i]);P.append(f[i])
    Q=np.array(Q);F=np.array(P);u,ix=np.unique(F,return_index=True);Q=Q[ix];F=u;tri=T[F]
    cen=tri.mean(1);nrm=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);nrm/=np.linalg.norm(nrm,axis=1)[:,None]
    R,t=kabsch(cen,Q)
    for _ in range(30):
        Pm=(Q-t)@R                     # contacts in mesh frame
        d=((Pm-tri[:,0])*nrm).sum(1);Pp=Pm-d[:,None]*nrm   # projection on face plane
        R,t=kabsch(Pp,Q)
    Pm=(Q-t)@R;d=np.abs(((Pm-tri[:,0])*nrm).sum(1))
    # in-triangle test (barycentric of projection)
    a,b,c=tri[:,0],tri[:,1],tri[:,2];v0,v1,v2=b-a,c-a,Pm-a
    d00=(v0*v0).sum(1);d01=(v0*v1).sum(1);d11=(v1*v1).sum(1);d20=(v2*v0).sum(1);d21=(v2*v1).sum(1);den=d00*d11-d01**2
    bv=(d11*d20-d01*d21)/den;bw=(d00*d21-d01*d20)/den;inside=(bv>=-.05)&(bw>=-.05)&(bv+bw<=1.05)
    out[inst]=dict(R=R,t=t)
    print(inst,'faces',len(F),'plane dist median %.3f mm p95 %.3f mm max %.3f mm; inside tri %.3f'%(np.median(d)*1e3,np.percentile(d,95)*1e3,d.max()*1e3,inside.mean()),'det',round(np.linalg.det(R),4))
pickle.dump(out,open('reg2.pkl','wb'))
