import json,re,struct,numpy as np,pickle
from scipy.spatial import cKDTree
U='/mnt/user-data/uploads/'
def load(p):
    b=open(p,'rb').read();n=struct.unpack('<I',b[80:84])[0]
    d=np.frombuffer(b[84:84+50*n],dtype=np.dtype([('n','<f4',3),('v','<f4',(3,3)),('a','<u2')]));return d['v'].astype(float)*1e-3
def sample(t,n,seed=0):
    a=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2;rng=np.random.default_rng(seed)
    i=rng.choice(len(t),n,p=a/a.sum());u=rng.random((n,2));m=u.sum(1)>1;u[m]=1-u[m]
    return t[i,0]+u[:,:1]*(t[i,1]-t[i,0])+u[:,1:]*(t[i,2]-t[i,0]),a
def kabsch(P,Q):
    pc,qc=P.mean(0),Q.mean(0);H=(P-pc).T@(Q-qc);U_,_,Vt=np.linalg.svd(H);D=np.diag([1,1,np.sign(np.linalg.det(Vt.T@U_.T))]);R=Vt.T@D@U_.T;return R,qc-R@pc
def icp(S,tree,Q,R,t,it=60,trim=.9):
    for _ in range(it):
        Qm=(Q-t)@R   # world->mesh frame
        d,ix=tree.query(Qm);k=d<=np.quantile(d,trim)
        # fit mesh pts S[ix] -> world Q
        R,t=kabsch(S[ix[k]],Q[k])
    d,_=tree.query((Q-t)@R);return R,t,d
rows=json.load(open(U+'all_candidates.json'))
meshes={'Pliers':load(U+'Pliers.stl'),'Rachet':load(U+'Rachet.stl'),'Screwdriver':load(U+'Screwdriver.stl')}
type_of={'Pliers_001':'Pliers','Pliers_002':'Pliers','Rachet_001':'Rachet','Screwdriver_001':'Screwdriver'}
out={}
for inst,ty in type_of.items():
    t=meshes[ty];S,area=sample(t,300000);tree=cKDTree(S)
    Q=np.vstack([np.array(r['contacts_world_m']) for r in rows if r['object_instance']==inst]);Q=np.unique(np.round(Q,5),axis=0)
    qs=Q[np.random.default_rng(1).choice(len(Q),min(20000,len(Q)),replace=False)]
    def pca(X):
        c=X.mean(0);w,v=np.linalg.eigh(np.cov((X-c).T));return c,v[:,::-1]
    cm,vm=pca(S);cq,vq=pca(qs);best=None
    for sg in [(1,1),(1,-1),(-1,1),(-1,-1)]:
        F=np.diag([sg[0],sg[1],1.]);Rr=vq@F@vm.T
        if np.linalg.det(Rr)<0:Rr=vq@np.diag([sg[0],sg[1],-1.])@vm.T
        tr=cq-Rr@cm
        R,tv,d=icp(S,tree,qs,Rr,tr)
        sc=np.median(d)
        if best is None or sc<best[0]:best=(sc,R,tv,d)
    sc,R,tv,d=best;_,_,dall=icp(S,tree,Q,R,tv,it=1)
    out[inst]=dict(R=R,t=tv,med=float(np.median(dall)),p95=float(np.percentile(dall,95)),frac_lt1mm=float((dall<.001).mean()))
    print(inst,'n_contacts',len(Q),'median %.2f mm p95 %.2f mm frac<1mm %.3f'%(np.median(dall)*1e3,np.percentile(dall,95)*1e3,(dall<.001).mean()))
pickle.dump(out,open('reg.pkl','wb'))
