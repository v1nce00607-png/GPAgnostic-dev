import json,numpy as np,pickle,collections as C
from scipy import ndimage
from scipy.spatial import cKDTree
import sys,io
_o=sys.stdout;sys.stdout=io.StringIO()
from reg import load,sample
sys.stdout=_o
U='/mnt/user-data/uploads/'
reg=pickle.load(open('reg2.pkl','rb'))
meshes={'Pliers':load(U+'Pliers.stl'),'Rachet':load(U+'Rachet.stl'),'Screwdriver':load(U+'Screwdriver.stl')}
type_of={'Pliers_001':'Pliers','Pliers_002':'Pliers','Rachet_001':'Rachet','Screwdriver_001':'Screwdriver'}
def com_estimates(t,pitch=.0005):
    # signed volume
    c0=t.reshape(-1,3).mean(0);a,b,c=t[:,0]-c0,t[:,1]-c0,t[:,2]-c0;dv=(a*np.cross(b,c)).sum(1)/6
    sv=(dv[:,None]*(a+b+c)/4).sum(0)/dv.sum()+c0;vol_sv=dv.sum()
    ar=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2;cen=t.mean(1);area=(ar[:,None]*cen).sum(0)/ar.sum()
    S,_=sample(t,1500000,seed=3);lo=S.min(0)-2*pitch;idx=np.floor((S-lo)/pitch).astype(int);shape=idx.max(0)+3
    g=np.zeros(shape,bool);g[tuple(idx.T)]=True
    cl=ndimage.binary_closing(np.pad(g,2),structure=ndimage.generate_binary_structure(3,2),iterations=1)
    sol=ndimage.binary_fill_holes(cl)[2:-2,2:-2,2:-2]|g
    ii=np.argwhere(sol);vox=lo+(ii.mean(0)+.5)*pitch;vol_vox=sol.sum()*pitch**3
    bb=(t.reshape(-1,3).min(0)+t.reshape(-1,3).max(0))/2
    return dict(voxel=vox,signed=sv,area=area,bbox=bb,vol_vox=vol_vox,vol_sv=vol_sv,vol_hull=None,filled_ratio=float(sol.sum()/max(g.sum(),1)))
rec=np.load('/tmp/reconstruction.npz');up=rec['plane'][:3]/np.linalg.norm(rec['plane'][:3]);gdir=-up
rows=json.load(open(U+'all_candidates.json'))
zs=np.array([np.array(r['world_from_tcp'])[:3,2] for r in rows]);print('mean cos(tcp z, gravity): %.3f (min %.3f)'%((zs@gdir).mean(),(zs@gdir).min()))
info={}
for inst,ty in type_of.items():
    if ty not in info:info[ty]=com_estimates(meshes[ty])
    e=info[ty];R,t=reg[inst]['R'],reg[inst]['t']
    V=meshes[ty].reshape(-1,3);L=np.ptp(V@np.linalg.svd(V-V.mean(0),full_matrices=False)[2][0])
    vox,sv,ar,bb=e['voxel'],e['signed'],e['area'],e['bbox']
    print(inst if inst.endswith('001') or ty!='Pliers' else inst,ty,'COM(m, mesh frame) voxel',np.round(vox*1e3,1),'signed',np.round(sv*1e3,1),'area',np.round(ar*1e3,1),'bbox',np.round(bb*1e3,1))
    print('   |voxel-signed| %.1f mm, |voxel-area| %.1f mm, |voxel-bbox| %.1f mm; vol_vox %.1f cm3 vol_signed %.1f cm3; fill ratio %.2f; L=%.0f mm'%(np.linalg.norm(vox-sv)*1e3,np.linalg.norm(vox-ar)*1e3,np.linalg.norm(vox-bb)*1e3,e['vol_vox']*1e6,e['vol_sv']*1e6,e['filled_ratio'],L*1e3))
pickle.dump(info,open('com.pkl','wb'))
