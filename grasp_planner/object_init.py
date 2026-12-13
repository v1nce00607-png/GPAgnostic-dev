"""Layers 1-2: CAD-independent object initialization (classical geometry, no neural networks).

Input : the fused metric RGB-D reconstruction (points, per-voxel view counts, RANSAC support plane).
Output: Object instances with the SAME interface as annotated CAD objects (mesh, T, audit), so the
        gripper-independent planner and every validation gate run unchanged.

Steps (every threshold is derived from measured data + a stated error probability; see records):
  1. support-plane noise sigma from points BELOW the plane (nothing physical is below the table top);
  2. height threshold t = z(alpha) * sigma;
  3. DBSCAN on points above t, eps from voxel-grid geometry + fused noise, min_samples from measured
     neighbour density (Poisson bound, adaptive_params.radius_min_neighbors);
  4. operating-envelope filter on cluster extent (stated specification, not a tuning constant);
  5. footprint region growing: low points (0 < h <= t) inside a cluster's occupied 2-D footprint join it;
  6. conservative occlusion-filled solid: every footprint column is occupied from the table up to the
     highest observation (the unseen underside is ASSUMED occupied -> collision-conservative), meshed by
     marching cubes (watertight);
  7. characterization: principal axes, extents, thickness profile, volume, centre of mass and mass as
     intervals with source labels (measured / estimated / assumed).

Dataset annotations (masks, CAD, poses) are NOT used here; evaluate_against_annotations() compares
the result with them afterwards, for evaluation only.
"""
import hashlib,math
import numpy as np,trimesh
from scipy.ndimage import binary_closing,maximum_filter
from scipy.spatial import cKDTree
from scipy.stats import norm
from sklearn.cluster import DBSCAN
from .models import Object,check,unit
from .adaptive_params import radius_min_neighbors,ParamLog,_rec

def plane_frame(plane):
    """Right-handed frame (e1,e2,n) with n the support-plane normal (pointing to the cameras)."""
    n=unit(plane[:3]);a=np.eye(3)[int(np.argmin(np.abs(n)))]
    e1=unit(a-(a@n)*n);return e1,np.cross(n,e1),n

def plane_noise_sigma(h):
    """sigma of the table surface from points below it: for a zero-mean normal residual,
    median(|h|) over the lower half = 0.6745*sigma -> sigma = 1.4826*median(|h_neg|)."""
    neg=-h[h<0]
    if len(neg)<100:raise ValueError('Too few points below the support plane to estimate its noise')
    s=float(1.4826*np.median(neg))
    return s,_rec('plane_sigma_m',s,'1.4826*median(|h|), h<0',dict(points_below_plane=int(len(neg))),
                  'plane fit unbiased; below-plane points are surface noise only (nothing is under the table top)')

def local_height_sigma(points,plane,cell):
    """Local noise of the fused height map: neighbouring cell means differ by sqrt(2)*sigma_local on a flat
    surface -> sigma_local = 1.4826*median(|dh|)/sqrt(2). Measured on the table band; unlike plane_sigma it
    excludes large-scale plane-model error (table warp, fit bias), which does not affect local valleys/gaps."""
    e1,e2,n=plane_frame(plane);ij,h,_=_grid(points,e1,e2,n,plane[3],cell);sh=ij.max(0)+1
    s=np.zeros(sh);c=np.zeros(sh);np.add.at(s,(ij[:,0],ij[:,1]),h);np.add.at(c,(ij[:,0],ij[:,1]),1)
    m=np.where(c>0,s/np.maximum(c,1),np.nan)
    d=np.concatenate([(m[1:]-m[:-1]).ravel(),(m[:,1:]-m[:,:-1]).ravel()]);d=d[np.isfinite(d)]
    if len(d)<100:raise ValueError('Too few table cells to measure local height noise')
    v=float(1.4826*np.median(np.abs(d))/math.sqrt(2))
    return v,_rec('local_height_sigma_m',v,'1.4826*median(|dh_neighbour cells|)/sqrt(2), table band |h|<=t',
                  dict(cell=cell,neighbour_pairs=int(len(d))),'flat table; neighbour cells independent')

def segmentation_parameters(points,h,plane,voxel,alpha,log):
    sigma,r=plane_noise_sigma(h);log.add(r)
    z=float(norm.isf(alpha))
    t=log.add(_rec('object_height_threshold_m',z*sigma,'z(alpha)*sigma_plane',dict(z=z,alpha=alpha,sigma=sigma),
                   'one-sided: a table point exceeds t with probability alpha (global plane error included)'))
    above=h>t
    if above.sum()<10:raise ValueError('No points above the support plane threshold')
    s_loc,r=local_height_sigma(points[np.abs(h)<=t],plane,voxel);log.add(r)
    # Two neighbouring fused samples are at most sqrt(3)*voxel apart on the grid; their difference
    # carries sqrt(2)*sigma_local measured noise (no extra 1/sqrt(n): sigma_local is already measured on fused data).
    eps=log.add(_rec('dbscan_eps_m',math.sqrt(3)*voxel+z*math.sqrt(2)*s_loc,'sqrt(3)*h + z*sqrt(2)*sigma_local',
                     dict(h=voxel,z=z,sigma_local=s_loc)))
    P=points[above];tree=cKDTree(P)
    sample=np.linspace(0,len(P)-1,min(len(P),5000)).astype(int)
    lam=float(np.median([len(x)-1 for x in tree.query_ball_point(P[sample],eps)]))
    n,r=radius_min_neighbors(lam,alpha);log.add(r)
    min_samples=log.add(_rec('dbscan_min_samples',max(3,n),'max(3, radius_min_neighbors(lam,alpha))',
                             dict(lam=lam,alpha=alpha,poisson_bound=n),'3 = smallest non-degenerate 3-D neighbourhood'))
    dyn=log.add(_rec('watershed_valley_dynamic_m',z*math.sqrt(2)*s_loc,'z*sqrt(2)*sigma_local',dict(z=z,sigma_local=s_loc),
                     'a valley separates two height maxima only if deeper than the noise of a height difference'))
    r=log.add(_rec('solid_lateral_radius_m',max(z*s_loc,math.sqrt(2)/2*voxel),'max(z*sigma_local, sqrt(2)/2*h)',
                   dict(z=z,sigma_local=s_loc,h=voxel),'surface within z*sigma of its samples; fused samples <= sqrt(2)*h apart in-plane'))
    return dict(sigma=sigma,sigma_local=s_loc,t=t,eps=eps,min_samples=int(min_samples),dyn=dyn,r=r,above=above)

def _grid(points,e1,e2,n,plane_d,cell):
    uv=np.column_stack([points@e1,points@e2]);h=points@n+plane_d
    lo=uv.min(0)-cell;ij=np.floor((uv-lo)/cell).astype(int);return ij,h,lo

class FreeSpace:
    """Space carving evidence from the depth maps (observed FREE space, never observed occupancy).
    A point X is seen free by a view if it projects into the image and lies in front of the observed surface:
    z(X) < d - m, d = min valid depth in the pixel block (min-pooled: the NEAREST surface in the block, so a
    flying pixel or a block edge can only shorten d, i.e. carve less). m = sqrt(3)/2*cell (any part of the
    sample's cell) + z(alpha)*sigma_d, sigma_d = 1.4826*e (e: Label Factory MEASURED median absolute depth error,
    MAD -> sigma). A view 'sees' X if d is valid and z(X) < d + m (not occluded).
    carve(X): seen free by >= 2 views AND by a strict majority of the views that see it (same majority rule as the
    mask vote; >= 2 so that one erroneous depth map cannot carve)."""
    def __init__(self,cell,depth_err_m,alpha):
        self.views=[];self.m=math.sqrt(3)/2*cell+float(norm.isf(alpha))*1.4826*depth_err_m
    def add(self,camera_from_world,K,depth,s):
        H,W=(depth.shape[0]//s)*s,(depth.shape[1]//s)*s
        D=np.where(depth[:H,:W]>0,depth[:H,:W],np.inf).reshape(H//s,s,W//s,s).min((1,3));D[~np.isfinite(D)]=0.
        Ks=np.array(K,float).copy();Ks[:2]/=s;Ks[0,2]-=.5-.5/s;Ks[1,2]-=.5-.5/s   # block-pixel intrinsics
        self.views.append((np.asarray(camera_from_world,float),Ks,D.astype(np.float32)))
    def votes(self,X):
        free=np.zeros(len(X),np.int32);seen=np.zeros(len(X),np.int32)
        for T,K,D in self.views:
            pc=X@T[:3,:3].T+T[:3,3];z=pc[:,2];zs=np.maximum(z,1e-9)
            u=np.floor(pc[:,0]/zs*K[0,0]+K[0,2]+.5).astype(int);v=np.floor(pc[:,1]/zs*K[1,1]+K[1,2]+.5).astype(int)
            ok=np.flatnonzero((z>0)&(u>=0)&(u<D.shape[1])&(v>=0)&(v<D.shape[0]))
            d=D[v[ok],u[ok]];val=d>0;ok,d=ok[val],d[val]
            vis=z[ok]<d+self.m;seen[ok[vis]]+=1;free[ok[z[ok]<d-self.m]]+=1
        return free,seen
    def carve(self,X):
        free,seen=self.votes(X);return (free>=2)&(2*free>seen)
    def record(self):
        return dict(views=len(self.views),margin_m=self.m,rule='free in >=2 views and in a strict majority of the views that see the sample',
                    margin_formula='sqrt(3)/2*cell + z(alpha)*1.4826*e_LF',source='Label Factory depth maps + camera poses (measured)')

def occlusion_filled_solid(points,plane,cell,radius=None,bottom=None,free=None):
    """Watertight solid: smooth lateral envelope of radius r around the observed points (plane projection),
    filled from the table (h=0) to the highest observation within reach. Returns (mesh, footprint dict).
    The unobserved underside is ASSUMED occupied (conservative).
    Lateral field g=clip(.5+(r+b-d)/cell,0,1), d = in-plane distance of a sample to the nearest point: a smooth,
    piecewise-linear wall instead of a binary cell staircase (whose corners stick out up to cell/sqrt2).
    Default r = sqrt(2)/2*cell (fused points are <= sqrt(2)*cell apart in-plane -> envelopes connect);
    callers pass r = max(z*sigma_local, sqrt(2)/2*cell)."""
    from skimage.measure import marching_cubes
    r=float(radius) if radius is not None else math.sqrt(2)/2*cell
    # Clipped linear interpolation under-shoots an iso-surface by <= (1.5-sqrt2)*cell (see vertical case): b compensates.
    b=(1.5-math.sqrt(2))*cell
    e1,e2,n=plane_frame(plane);uv=np.column_stack([points@e1,points@e2]);h=points@n+plane[3]
    pad=int(np.ceil((r+b)/cell))+1;lo=uv.min(0)-pad*cell;shape=np.ceil((uv.max(0)+pad*cell-lo)/cell).astype(int)+1
    gi,gj=np.meshgrid(np.arange(shape[0]),np.arange(shape[1]),indexing='ij');C=np.column_stack([gi.ravel(),gj.ravel()])*cell+lo
    tree=cKDTree(uv);d=tree.query(C,distance_upper_bound=r+b+cell)[0]
    near=np.isfinite(d)
    top=np.zeros(len(C))
    # Conservative top: highest point whose envelope can reach anywhere between this sample and its neighbours.
    for k,nb in zip(np.flatnonzero(near),tree.query_ball_point(C[near],r+b+cell)):top[k]=h[nb].max() if nb else 0.
    top=np.maximum(top,cell).reshape(shape);g=np.where(near,np.clip(.5+(r+b-d)/cell,0.,1.),0.).reshape(shape)
    nz=int(np.ceil((top.max()+b)/cell))+1;zc=(np.arange(nz)+.5)*cell
    vol=np.zeros((shape[0]+2,shape[1]+2,nz+2),np.float32)
    occ=np.minimum(g[:,:,None],np.clip((top[:,:,None]+b-zc)/cell+.5,0.,1.))
    if bottom is not None:   # bottom(uv samples) -> fill height lower limit (mass model); never above top - cell
        bot=np.minimum(np.asarray(bottom(C),float).reshape(shape),top-cell)
        occ=np.minimum(occ,np.clip((zc-bot[:,:,None]+b)/cell+.5,0.,1.))
    carved=0
    if free is not None:   # space carving of the ASSUMED fill only: samples near an observed point are never carved
        I=np.argwhere(occ>0);W=-plane[3]*n+(I[:,0]*cell+lo[0])[:,None]*e1+(I[:,1]*cell+lo[1])[:,None]*e2+zc[I[:,2]][:,None]*n
        far=~np.isfinite(cKDTree(points).query(W,distance_upper_bound=math.sqrt(3)*cell)[0])   # the 8 samples around each point stay: every observed point remains inside
        cut=np.zeros(len(I),bool);cut[far]=free.carve(W[far])
        occ[tuple(I[cut].T)]=0.;carved=int(cut.sum())
    vol[1:-1,1:-1,1:-1]=occ
    v,f,_,_=marching_cubes(vol,level=.5)
    # padded index i <-> sample i-1 at (i-1)*cell+lo (in-plane) / centre (i-1+.5)*cell (height); bottom face -> h=0
    a_=(v[:,0]-1)*cell+lo[0];b_=(v[:,1]-1)*cell+lo[1];c=(v[:,2]-1+.5)*cell
    world=-plane[3]*n+a_[:,None]*e1+b_[:,None]*e2+c[:,None]*n
    mesh=trimesh.Trimesh(world,f[:,::-1],process=True)
    if mesh.volume<0:mesh.invert()
    inside=(g>=.5)
    return mesh,dict(cells_footprint=int(inside.sum()),cell_m=cell,lateral_radius_m=r,interp_bias_m=b,
                     max_height_m=float(top.max()),fill_policy='smooth r-envelope of observed points, table-to-top (unseen underside assumed occupied)'
                     +('; samples seen FREE by the depth maps carved (FreeSpace), samples within sqrt(3)*cell of an observed point kept' if free is not None else ''),
                     carved_samples=carved)

def mass_model(points,plane,cell,radius,eps,min_samples,table_t,free=None):
    """REPORT-ONLY solid for centre of mass / volume; NOT the collision solid (that one stays conservative).
    Two differences to the collision solid:
    (i) DBSCAN noise is dropped (neither a core point, i.e. >= min_samples neighbours within eps, nor within eps of
        one: the segmentation's own criterion): a few stray returns 80 mm up (0007) otherwise raise whole columns;
    (ii) each cross-section along the major axis (width eps, the connectivity scale) is filled down to its lowest
        observed point, not to the table: a tool leaning on a box (0001) is not a solid column to the table.
        A section whose lowest point is within table_t + cell of the base touches it (its points below table_t
        were classified as base by construction) and is filled to h=0.
    Returns (mesh, info)."""
    tr=cKDTree(points);core=tr.query_ball_point(points,eps,return_length=True)>=min_samples
    # DBSCAN non-noise: core points and points within eps of a core point (edge/rim returns stay)
    keep=core.copy()
    if core.sum()>=10:keep|=np.isfinite(cKDTree(points[core]).query(points,distance_upper_bound=eps)[0])
    else:keep[:]=True
    q=points[keep]
    e1,e2,n=plane_frame(plane);uv=np.column_stack([q@e1,q@e2]);h=q@n+plane[3]
    _,_,vh=np.linalg.svd(uv-uv.mean(0),full_matrices=False);a=vh[0];s=uv@a
    edges=np.arange(s.min(),s.max()+eps,eps);k=np.clip(np.digitize(s,edges)-1,0,len(edges)-2)
    cen,low=[],[]
    for i in range(len(edges)-1):
        m=k==i
        if m.any():cen.append((edges[i]+edges[i+1])/2);lo=float(h[m].min());low.append(0. if lo<=table_t+cell else lo)
    cen,low=np.array(cen),np.array(low)
    mesh,foot=occlusion_filled_solid(q,plane,cell,radius,bottom=lambda C:np.interp(C@a,cen,low),free=free)
    return mesh,dict(carved_samples=foot['carved_samples'],points_used=int(len(q)),isolated_points_dropped=int(len(points)-len(q)),section_width_m=float(eps),
                     sections=int(len(cen)),sections_above_base=int((low>0).sum()),max_section_bottom_m=float(low.max()),
                     fill_policy='per major-axis section: lowest observed point to top (base if within table_t + cell)')

def characterize(mesh,points,plane,cell,cfg,mm=None,depth_err_m=0.):
    """Principal axes, extents, thickness profile, volume, COM and mass as labelled intervals."""
    e1,e2,n=plane_frame(plane)
    uv=np.column_stack([points@e1,points@e2]);c=uv-uv.mean(0)
    _,_,vh=np.linalg.svd(c,full_matrices=False);major=unit(vh[0][0]*e1+vh[0][1]*e2);minor=np.cross(n,major)
    R=np.column_stack([major,minor,n])
    com=np.asarray(mesh.center_mass) if mesh.is_watertight else mesh.centroid
    T=np.eye(4);T[:3,:3]=R;T[:3,3]=com
    local=mesh.vertices@R;ext=local.max(0)-local.min(0)
    # thickness profile along the major axis (width across the minor axis, height above table)
    s=points@major;bins=np.arange(s.min(),s.max()+cell,cell)
    prof=[]
    for a,b in zip(bins[:-1],bins[1:]):
        m=(s>=a)&(s<b)
        if m.sum()>=2:prof.append((float((a+b)/2-s.mean()),float(np.ptp(points[m]@minor)+cell),float((points[m]@n+plane[3]).max())))
    prof=np.array(prof) if prof else np.zeros((0,3))
    vol=float(mesh.volume) if mesh.is_watertight else None
    com_r=float(np.linalg.norm(com-points.mean(0))+cell/2)
    rho=cfg.object_density_interval_kg_m3
    mass=[vol*rho[0],vol*rho[1]] if vol else None
    cap=cfg.object_mass_max_kg;above=bool(mass and cap and mass[0]>cap)
    if mass and cap:mass=[min(mass[0],cap),min(mass[1],cap)]   # objects above the envelope are out of scope, not heavier grasps
    return T,dict(
        frame='columns of world_from_object rotation: major axis, minor axis, support normal',
        principal_axes_world=dict(major=major,minor=minor,normal=n),
        extents_m=dict(value=ext,source='measured',note='of the occlusion-filled solid; height includes the assumed underside'),
        thickness_profile=dict(columns=['offset_along_major_m','width_across_minor_m','height_above_table_m'],values=prof,source='measured',
                               width_interval_m=[float(prof[:,1].min()),float(prof[:,1].max())] if len(prof) else None),
        volume_m3=dict(value=vol,source='estimated',note='upper bound: unseen underside filled to the table'),
        center_of_mass_world_m=(dict(value=com,radius_m=com_r,source='estimated',
                                    assumptions='uniform density over the occlusion-filled solid; radius = |COM - observed-point centroid| + cell/2 (model disagreement)')
                                if mm is None else mass_model_com(mm,com,points,cell,depth_err_m)),
        mass_kg=dict(interval=mass,source='assumed',assumptions=f'volume (estimated, upper bound) x density interval {list(rho)} kg/m^3 (assumed material range)'
                    +(f'; capped at the operating envelope {cap} kg (user decision)' if cap else ''),above_envelope=above),
        friction_coefficient=dict(interval=list(cfg.object_friction_interval),source='assumed',assumptions='conservative material-pair range; not measured'))

def mass_model_com(mm,com_fill,points,cell,depth_err_m=0.):
    """COM of the mass model (uniform density). Radius = |COM - observed-point centroid| + cell/2 + e, with e the
    Label Factory MEASURED median absolute depth error (every point, hence the solid, is displaced by ~e).
    Checked against CAD (evaluation only, scripts/analysis/com_vs_cad.py): covers 16/16 targets of 0000/0001/0002/0007;
    without e 10/16. The rule was chosen AFTER seeing these 16 cases: an independent check is still due."""
    mesh,info=mm
    if not mesh.is_watertight:
        return dict(value=com_fill,radius_m=float(np.linalg.norm(com_fill-points.mean(0))+cell/2),source='estimated',
                    assumptions='mass model not watertight: occlusion-filled solid used',mass_model=info)
    c=np.asarray(mesh.center_mass)
    r=float(np.linalg.norm(c-points.mean(0))+cell/2+depth_err_m)
    return dict(value=c,radius_m=r,source='estimated',mass_model=dict(info,volume_m3=float(mesh.volume)),
                assumptions='uniform density over the mass-model solid (isolated points dropped, sections filled to their lowest observed point); '
                            f'radius = |COM - observed-point centroid| + cell/2 + LF median depth error ({depth_err_m*1e3:.1f} mm)')

def _sha(mesh):
    return hashlib.sha256(np.ascontiguousarray(mesh.vertices,np.float64).tobytes()+np.ascontiguousarray(mesh.faces,np.int64).tobytes()).hexdigest()

def split_touching(pts,h,plane,cell,dyn):
    """Split one Euclidean cluster at height-map valleys deeper than `dyn` (2.5-D watershed, classical).
    Returns (segment id per point, audit incl. segment adjacency)."""
    from scipy.ndimage import label as connected
    from skimage.morphology import h_maxima
    from skimage.segmentation import watershed
    e1,e2,n=plane_frame(plane);ij,_,_=_grid(pts,e1,e2,n,plane[3],cell);shape=ij.max(0)+1
    top=np.zeros(shape);np.maximum.at(top,(ij[:,0],ij[:,1]),h)
    foot=binary_closing(top>0,structure=np.ones((3,3)))|(top>0)
    # sampling gaps (empty cells) must not act as valleys: fill them with the neighbour maximum
    top=np.where(top>0,top,np.where(foot,maximum_filter(top,size=3),0.))
    ws=watershed(-top,connected(h_maxima(top,dyn))[0],mask=foot)
    adj={}
    for a,b in ((ws[1:,:],ws[:-1,:]),(ws[:,1:],ws[:,:-1])):
        m=(a>0)&(b>0)&(a!=b)
        for x,y in set(zip(a[m].tolist(),b[m].tolist())):
            adj.setdefault(x,set()).add(y);adj.setdefault(y,set()).add(x)
    return ws[ij[:,0],ij[:,1]],dict(valley_dynamic_m=dyn,segments=int(ws.max()),
                                    adjacency={int(k):sorted(int(x) for x in v) for k,v in adj.items()})

def initialize_observed_objects(rec,cfg,depth_err_m=0.):
    """Segment, mesh and characterize objects. Returns (labels, objects, report).
    labels: per reconstruction point, 0 = environment/table, k = object id (1-based)."""
    log=ParamLog();P=rec.points;e1,e2,n=plane_frame(rec.plane);h=P@n+rec.plane[3]
    prm=segmentation_parameters(P,h,rec.plane,cfg.voxel_m,cfg.segmentation_alpha,log)
    idx=np.flatnonzero(prm['above'])
    db=DBSCAN(eps=prm['eps'],min_samples=prm['min_samples'],n_jobs=1).fit(P[idx]);cl=db.labels_.copy()
    # Splitting uses core samples only (density >= what a genuine surface reaches with prob 1-alpha).
    # Non-core samples within eps of a segment are its rim (DBSCAN border definition, same eps); they are
    # attached after the split so sparse oblique side views neither seed nor bridge segments.
    core=np.zeros(len(idx),bool);core[db.core_sample_indices_]=True;cl[~core]=-1;noncore=idx[~core]
    labels=np.zeros(len(P),int);objects=[];clusters=[]
    lo_ws=np.asarray(cfg.workspace_bounds_m[0]) if cfg.workspace_bounds_m else None
    hi_ws=np.asarray(cfg.workspace_bounds_m[1]) if cfg.workspace_bounds_m else None
    low=np.flatnonzero((h>0)&(h<=prm['t']));table=np.flatnonzero(np.abs(h)<=prm['t'])
    for k in sorted(set(cl)-{-1}):
        members=idx[cl==k];pts=P[members]
        touches=bool(lo_ws is not None and (np.any(pts.min(0)<=lo_ws+cfg.voxel_m) or np.any(pts.max(0)>=hi_ws-cfg.voxel_m)))
        info=dict(cluster=int(k),points_above_threshold=int(len(members)),touches_workspace_boundary=touches)
        # Cut by the workspace box -> incomplete geometry: keep as obstacle, request another observation.
        if touches:
            clusters.append({**info,'accepted':False,'reason':'touches workspace boundary: incomplete observation'});continue
        seg,split=split_touching(pts,h[members],rec.plane,cfg.voxel_m,prm['dyn'])
        info['watershed']=split
        d,j=cKDTree(pts).query(P[noncore],distance_upper_bound=prm['eps'])
        rim_seg=np.zeros(len(noncore),int);ok=np.isfinite(d);rim_seg[ok]=seg[j[ok]]
        for s_id in sorted(set(seg)-{0}):
            sm=members[seg==s_id];sp=P[sm]
            uv=np.column_stack([sp@e1,sp@e2]);_,_,vh=np.linalg.svd(uv-uv.mean(0),full_matrices=False)
            largest=float(np.ptp((uv-uv.mean(0))@vh.T,axis=0).max())
            lowest=float(h[sm].min());supported=lowest<=prm['t']+prm['eps']
            sinfo=dict(segment=int(s_id),points=int(len(sm)),largest_planar_extent_m=largest,lowest_height_m=lowest,
                       supported_by_table=bool(supported),adjacent_segments=split['adjacency'].get(int(s_id),[]))
            if not(cfg.object_extent_envelope_m[0]<=largest<=cfg.object_extent_envelope_m[1]):
                info.setdefault('segments',[]).append({**sinfo,'accepted':False,'reason':'outside operating envelope extent (kept as obstacle)'});continue
            oid=len(objects)+1
            # footprint region growing (see module doc, step 5)
            rim=noncore[(rim_seg==s_id)&(labels[noncore]==0)]
            # Rim must clear the LOCAL table: h0 = median table height within eps of the segment, noise sigma_local,
            # Bonferroni over the N band table points -> P(any table point accepted as rim) <= alpha.
            dd=cKDTree(sp).query(P[table],distance_upper_bound=prm['eps'])[0];band=table[np.isfinite(dd)]
            rim_thr=(float(np.median(h[band]))+float(norm.isf(cfg.segmentation_alpha/len(band)))*prm['sigma_local']) if len(band) else prm['t']
            rim=rim[h[rim]>rim_thr];sm=np.r_[sm,rim]
            ij,_,lo=_grid(P[sm],e1,e2,n,rec.plane[3],cfg.voxel_m);cells=set(map(tuple,ij))
            lij=np.floor((np.column_stack([P[low]@e1,P[low]@e2])-lo)/cfg.voxel_m).astype(int)
            grow=low[np.array([tuple(x) in cells for x in lij],bool)] if len(low) else low
            grow=grow[labels[grow]==0]
            labels[sm]=oid;labels[grow]=oid
            obj_pts=P[labels==oid]
            try:
                mesh,foot=occlusion_filled_solid(obj_pts,rec.plane,cfg.voxel_m,prm['r'])
            except (ValueError,RuntimeError) as e:
                labels[labels==oid]=0;info.setdefault('segments',[]).append({**sinfo,'accepted':False,'reason':f'solid construction failed: {e}'});continue
            mm=mass_model(obj_pts,rec.plane,cfg.voxel_m,prm['r'],prm['eps'],prm['min_samples'],prm['t']) if cfg.com_mass_model else None
            T,props=characterize(mesh,obj_pts,rec.plane,cfg.voxel_m,cfg,mm,depth_err_m)
            if sinfo['adjacent_segments']:
                props['center_of_mass_world_m']['reliable']=False
                props['center_of_mass_world_m']['note']='segment touches other segments: may be part of a larger object or rest on one'
            audit=dict(source='observed_point_cloud',cad_used=False,annotations_used=False,sha256=_sha(mesh),
                       observed_points=int(len(obj_pts)),rim_border_points=int(len(rim)),rim_height_threshold_m=float(rim_thr),footprint_grown_points=int(len(grow)),watertight=bool(mesh.is_watertight),
                       vertices=len(mesh.vertices),faces=len(mesh.faces),extents_m=mesh.extents.tolist(),
                       supported_by_table=bool(supported),adjacent_segments=sinfo['adjacent_segments'],cluster=int(k),
                       solid=foot,properties=props)
            name=f'observed_{oid:02d}'
            objects.append(Object(oid,name,'observed_segment',mesh,T,audit,source='observed'))
            info.setdefault('segments',[]).append({**sinfo,'accepted':True,'object':name})
        clusters.append({**info,'accepted':any(x.get('accepted') for x in info.get('segments',[]))})
    report=dict(method='support-plane removal + DBSCAN + height-map watershed split + footprint region growing + occlusion-filled solid (no NN, no CAD, no annotations)',
                parameters=log.items,clusters=clusters,objects={o.name:o.audit for o in objects},
                unassigned_noise_points=int((cl==-1).sum()),
                limitations=['2.5-D watershed: stacked/crossing objects can be split or merged wrongly (over-split preferred: other parts stay obstacles)',
                             'objects thinner than the height threshold are invisible to segmentation',
                             'occlusion fill over-estimates volume under overhangs (collision-conservative, biases COM)'])
    return labels,objects,report

def evaluate_against_annotations(reference,rec,objects,cfg,samples=60000):
    """EVALUATION ONLY: compare observed segments with the annotated CAD objects of the dataset.
    A reconstruction point 'belongs' to an annotated object if it lies within sensor_uncertainty_m of its
    sampled CAD surface. Per segment: purity (share of its points on its dominant object); per annotated
    object: which segments cover it and the best single-segment recall (over-split / merge diagnosis)."""
    tol=cfg.sensor_uncertainty_m;P=rec.points
    own=np.full(len(P),-1);best=np.full(len(P),np.inf)
    for j,r in enumerate(reference.objects):
        d=cKDTree(trimesh.sample.sample_surface(r.mesh,samples,seed=0)[0]).query(P,distance_upper_bound=tol,workers=-1)[0]
        m=d<best;own[m]=j;best[m]=d[m]
    own[~np.isfinite(best)]=-1
    seg={}
    for o in objects:
        lab=own[rec.labels==o.id]
        if not len(lab):seg[o.name]=dict(points=0);continue
        c=np.bincount(lab+1,minlength=len(reference.objects)+1)
        dom=int(np.argmax(c[1:]))
        seg[o.name]=dict(points=int(len(lab)),dominant=reference.objects[dom].name if c[1:].max()>0 else None,
                         purity=float(c[1:].max()/len(lab)),unmatched_share=float(c[0]/len(lab)),
                         mixed_objects=[reference.objects[i].name for i in np.flatnonzero(c[1:]>=.1*len(lab))])
    ann={}
    for j,r in enumerate(reference.objects):
        tot=int((own==j).sum());cover={o.name:int(((own==j)&(rec.labels==o.id)).sum()) for o in objects}
        cover={k:v for k,v in cover.items() if v}
        ann[r.name]=dict(reconstruction_points=tot,covered_by=cover,
                         best_segment_recall=(max(cover.values())/tot if cover and tot else 0.),
                         any_segment_recall=(sum(cover.values())/tot if tot else 0.))
    return dict(meaning='evaluation only; annotations were not inputs',tolerance_m=tol,segments=seg,annotated=ann)

def local_support_plane(P,own,plane,prm,cfg,seed=0):
    """The surface a target RESTS on, if it is not the table (e.g. a tool lying on a box). Same split rule as the
    table: fit the support from NON-target points in contact with the target, then points within
    t_s = z(alpha)*sigma_s of it are support, not object. Candidates: non-target points touching it (3-D eps). Accepted only if (i) a static rest is possible: tilt
    <= atan(mu_max) (upper friction bound), (ii) the target lies above it (>= half its points above t_s),
    (iii) it is not the table itself (offset at the target > table t). Returns dict or None (table stays)."""
    _,_,n=plane_frame(plane);h=P@n+plane[3]
    mask=np.zeros(len(P),bool);mask[own]=True
    # A support TOUCHES the object: non-target points within the segmentation connectivity eps in 3-D (the table
    # under a raised tool is not in contact and must not win by point count), not above the target's top.
    near=np.unique(np.concatenate([np.asarray(x,int) for x in cKDTree(P[~mask]).query_ball_point(P[own],prm['dbscan_eps_m'])]))
    if not len(near):return None
    cand=P[np.flatnonzero(~mask)[near]];cand=cand[(cand@n+plane[3])<(h[own].max())]
    if len(cand)<prm['dbscan_min_samples']:return None
    z=float(norm.isf(cfg.segmentation_alpha));thr=prm['object_height_threshold_m'];cos_max=1/np.sqrt(1+max(cfg.object_friction_interval)**2)
    rng=np.random.default_rng(seed);best=None;it=0;need=1000
    while it<need:   # adaptive RANSAC: stop when P(no all-inlier triple) < alpha
        it+=1;a,b,c=cand[rng.choice(len(cand),3,replace=False)];m=np.cross(b-a,c-a)
        if np.linalg.norm(m)<1e-12:continue
        m=unit(m);m=m if m@n>0 else -m
        if m@n<cos_max:continue
        k=int((np.abs((cand-a)@m)<thr).sum())
        if best is None or k>best[0]:
            best=(k,m,-m@a);w=k/len(cand);need=min(1000,int(np.ceil(np.log(cfg.segmentation_alpha)/np.log(max(1e-12,1-w**3)))))
    if best is None or best[0]<prm['dbscan_min_samples']:return None
    _,m,d=best;inl=cand[np.abs(cand@m+d)<thr];c0=inl.mean(0);_,_,vh=np.linalg.svd(inl-c0,full_matrices=False)
    m=vh[-1]*(1 if vh[-1]@n>0 else -1);d=-m@c0
    if m@n<cos_max:return None
    try:sig,_=plane_noise_sigma(cand@m+d)
    except ValueError:return None
    ts=z*sig;hs=P[own]@m+d;centre=P[own].mean(0)
    offset=float((centre-(centre@m+d)*m)@n+plane[3])   # table height of the support point under the target centre
    if offset<=thr or np.mean(hs>ts)<.5:return None
    return dict(plane=np.r_[m,d],sigma_m=sig,threshold_m=ts,inliers=int(len(inl)),candidates=int(len(cand)),
                tilt_deg=float(np.degrees(np.arccos(np.clip(m@n,-1,1)))),tilt_limit_deg=float(np.degrees(np.arccos(cos_max))),
                height_above_table_m=offset,support_points_removed=int((hs<=ts).sum()),keep=hs>ts)

def restrict_tolerance(member,exact,segl):
    """Tolerance votes may move a point into an instance only if the point is unsegmented (segl==0) or its geometric
    segment's exact-mask majority is that same instance; otherwise the exact-mask decision stands.
    member/exact: per-point instance column (-1 undecided, 0 none); segl: geometric segment id (0 = none)."""
    segmaj={}
    for k in np.unique(segl[segl>0]):
        dec=exact[(segl==k)&(exact>=0)];segmaj[k]=np.bincount(dec).argmax() if len(dec) else 0
    sm=np.array([segmaj.get(k,-2) for k in segl]);allow=(segl==0)|(sm==member)
    return np.where(allow,member,exact),int((~allow&(member>0)&(exact!=member)).sum())

def select_targets_by_masks(reference,rec,objects,cfg,eps,radius,prm=None):
    """TARGET SELECTION ONLY (user decision 2026-12-03): only annotated instances may be grasped; everything else
    (unannotated boxes, background) stays an environment obstacle. Per segmented point, depth-consistent
    multi-view votes of the instance masks decide membership: a point belongs to instance k iff k holds a strict
    majority (>1/2) of its votes; points without a majority stay with their segment's majority instance, if any.
    Geometry is unchanged in kind: each target is re-meshed from its own OBSERVED points (occlusion-filled solid).
    Returns (targets with contiguous ids, labels, report)."""
    from .models import transform
    P=rec.points;seg_idx=np.flatnonzero(rec.labels>0)
    if cfg.mask_vote_near_points and prm:
        # Points above the table threshold that never joined a segment (non-core / rejected rim, e.g. a tool's
        # lower flank and edge returns) but lie within eps of one also get the mask vote; else they stay
        # obstacles without ever being asked, and block the jaws closing onto the tool's own base.
        h=P@rec.plane[:3]+rec.plane[3];cand=np.flatnonzero((rec.labels==0)&((h>prm['object_height_threshold_m'])|cfg.exact_mask_membership))   # exact masks: low points too (the tool reaches the table)
        if len(cand):cand=cand[np.isfinite(cKDTree(P[seg_idx]).query(P[cand],distance_upper_bound=eps)[0])]
        seg_idx=np.concatenate([seg_idx,cand])
    Q=P[seg_idx]
    names={o.id:o.name for o in reference.objects};ids=sorted(names);col={k:j+1 for j,k in enumerate(ids)}   # col 0 = no instance
    V=np.zeros((len(Q),len(ids)+1),np.int32);obs=np.zeros(len(Q),np.int32);Vx=np.zeros_like(V)   # Vx: exact-mask votes
    frames=np.linspace(0,len(reference.poses)-1,min(cfg.evidence_frames,len(reference.poses))).astype(int)
    tol_m=None
    _rp=reference.root/'reconstruction/metric_alignment/depth_scale_report.json'
    depth_err=float(__import__('json').loads(_rp.read_text())['median_absolute_depth_error_m']) if _rp.exists() else 0.
    if cfg.exact_mask_membership and cfg.mask_tolerance_depth_error:
        # Mask tolerance = Label Factory's MEASURED median absolute depth error e of this scene: a point's 3-D
        # position error (dominated by depth) displaces its projection in another view by up to ~e. At the
        # median, membership "within e of the mask" is a p=0.5 decision, the same level as the majority vote.
        # Per point and view: pixel distance to the instance mask <= fx*e/z. Absent report -> exact (0 px).
        import json as _j
        rp=reference.root/'reconstruction/metric_alignment/depth_scale_report.json'
        tol_m=float(_j.loads(rp.read_text())['median_absolute_depth_error_m']) if rp.exists() else None
    from scipy.ndimage import distance_transform_edt
    fs=FreeSpace(cfg.voxel_m,depth_err,cfg.segmentation_alpha) if cfg.space_carving else None
    for i in frames:
        po=reference.poses[i];_,depth,mask=reference.frame(po['frame_id'])
        if fs is not None:fs.add(po['camera_from_world'],reference.K,depth,cfg.pixel_stride)
        pc=transform(Q,po['camera_from_world']);z=pc[:,2]
        x=np.rint(pc[:,0]/np.maximum(z,1e-9)*reference.K[0,0]+reference.K[0,2]).astype(int)
        y=np.rint(pc[:,1]/np.maximum(z,1e-9)*reference.K[1,1]+reference.K[1,2]).astype(int)
        ok=np.flatnonzero((z>0)&(x>=0)&(x<depth.shape[1])&(y>=0)&(y<depth.shape[0]))
        ok=ok[np.abs(depth[y[ok],x[ok]]-z[ok])<=cfg.depth_agreement_m]
        # Same mask-boundary tolerance as cleaning.filter_scene (5 px window): absorbs the measured ~2 mm
        # reconstruction/annotation offset (~2-3 px at working distance). Background vote only if no
        # dilated instance mask covers the pixel.
        hit=np.zeros(len(ok),bool);hitx=np.zeros(len(ok),bool)
        for k in ids:
            dx=(mask==k)[y[ok],x[ok]]
            if tol_m:d=(distance_transform_edt(mask!=k)[y[ok],x[ok]]<=reference.K[0,0]*tol_m/z[ok]) if (mask==k).any() else np.zeros(len(ok),bool)   # edt is undefined without any mask pixel
            else:d=(dx if cfg.exact_mask_membership else maximum_filter(mask==k,size=5)[y[ok],x[ok]])
            np.add.at(V,(ok[d],col[k]),1);hit|=d;np.add.at(Vx,(ok[dx],col[k]),1);hitx|=dx
        np.add.at(V,(ok[~hit],0),1);np.add.at(Vx,(ok[~hitx],0),1);obs[ok]+=1
    tot=obs;win=V.argmax(1);major=V[np.arange(len(V)),win]*2>tot
    member=np.where(major,win,-1)                        # -1 undecided, 0 not an annotated instance
    segl=rec.labels[seg_idx]
    if tol_m:
        # The tolerance is lateral (image-space). A point of ANOTHER geometric segment (e.g. the vertical face of a
        # box next to the tool, 0007: 80-165 points at 40-119 mm joined a 20 mm tool) must not join an instance
        # through the tolerance alone: it keeps its exact-mask decision unless its segment's exact-mask majority is
        # that instance. Unsegmented points (no geometric evidence either way) keep the tolerance decision.
        winx=Vx.argmax(1);mx=np.where(Vx[np.arange(len(Vx)),winx]*2>tot,winx,-1)
        member,tol_rejected=restrict_tolerance(member,mx,segl)
    for k in (np.unique(segl) if not cfg.exact_mask_membership else []):   # exact: undecided points are NOT the tool
        if k==0:continue   # near points (mask_vote_near_points) belong to no segment: no segment-majority fallback
        s=segl==k;dec=member[s&(member>=0)]
        if len(dec):
            w=np.bincount(dec,minlength=len(ids)+1).argmax()
            member[s&(member<0)]=w
    member[member<0]=0
    # Mask-rejected point next to a target (within the segmentation eps) WITH direct evidence for it (>=1
    # depth-consistent view inside that target's dilated mask) is the target's shell: annotation/reconstruction
    # offset beyond the pixel tolerance. Without such evidence (e.g. a box under a tool) it stays an obstacle.
    bg=np.flatnonzero(member==0);absorbed=0
    cs=sorted(set(member[member>0].tolist()))
    if len(bg) and cs and not cfg.exact_mask_membership:   # exact: no shell absorption (mask decides alone)
        D=np.stack([cKDTree(Q[member==c]).query(Q[bg],distance_upper_bound=eps)[0] for c in cs],1)
        near=np.argmin(D,1);ok=np.isfinite(D[np.arange(len(bg)),near])
        c=np.asarray(cs)[near];ok&=V[bg,c]>0
        member[bg[ok]]=c[ok];absorbed=int(ok.sum())
    e1,e2,n=plane_frame(rec.plane);labels=np.zeros_like(rec.labels);kept=[];rep={}
    for k in ids:
        pts_idx=seg_idx[member==col[k]];name=names[k]
        if len(pts_idx)<10:rep[name]=dict(points=int(len(pts_idx)),role='not observed as a segment');continue
        support=local_support_plane(P,pts_idx,rec.plane,prm,cfg) if cfg.local_support_planes and prm else None
        if support is not None:pts_idx=pts_idx[support.pop('keep')]   # support-surface points return to the obstacle
        base=rec.plane if support is None else support['plane']
        pts=P[pts_idx];uv=np.column_stack([pts@e1,pts@e2]);_,_,vh=np.linalg.svd(uv-uv.mean(0),full_matrices=False)
        largest=float(np.ptp((uv-uv.mean(0))@vh.T,axis=0).max())
        src=sorted({int(x) for x in rec.labels[pts_idx]})
        info=dict(points=int(len(pts_idx)),from_segments=[o.name for o in objects if o.id in src],largest_planar_extent_m=largest)
        if support is not None:info['local_support_plane']={k:(v.tolist() if hasattr(v,'tolist') else v) for k,v in support.items()}
        if not(cfg.object_extent_envelope_m[0]<=largest<=cfg.object_extent_envelope_m[1]):
            rep[name]={**info,'role':'obstacle (outside operating envelope extent)'};continue
        try:mesh,foot=occlusion_filled_solid(pts,base,cfg.voxel_m,radius,free=fs)
        except (ValueError,RuntimeError) as e:rep[name]={**info,'role':f'obstacle (solid failed: {e})'};continue
        oid=len(kept)+1;labels[pts_idx]=oid
        mm=None
        if cfg.com_mass_model and prm:
            try:mm=mass_model(pts,base,cfg.voxel_m,radius,prm['dbscan_eps_m'],prm['dbscan_min_samples'],
                              prm['object_height_threshold_m'] if support is None else support['threshold_m'],free=fs)
            except (ValueError,RuntimeError):mm=None
        T,props=characterize(mesh,pts,base,cfg.voxel_m,cfg,mm,depth_err)
        audit=dict(source='observed_point_cloud',cad_used=False,annotations_used='instance masks for target selection/membership only',
                   sha256=_sha(mesh),observed_points=int(len(pts)),watertight=bool(mesh.is_watertight),vertices=len(mesh.vertices),
                   faces=len(mesh.faces),extents_m=mesh.extents.tolist(),solid=foot,properties=props,target_selection=info)
        kept.append(Object(oid,f'target_{oid:02d}','observed_target',mesh,T,audit,source='observed'))
        rep[name]={**info,'role':'pick_target','object':kept[-1].name}
    rep['_mask_tolerance']=dict(other_segment_points_kept_exact=tol_rejected,value_m=tol_m,source='Label Factory depth_scale_report median_absolute_depth_error_m',decision='user 2026-12-04') if tol_m else dict(value_m=0.)
    if fs is not None:rep['_space_carving']=fs.record()
    rep['_not_annotated_points_now_obstacles']=int((member==0).sum());rep['_shell_points_absorbed_within_eps']=int(absorbed)
    rep['_near_unsegmented_points_voted']=int((segl==0).sum());rep['_near_unsegmented_points_now_target']=int(((segl==0)&(member>0)).sum())
    return kept,labels,dict(meaning='annotation masks decide WHICH observed points are pick targets; geometry stays observed',
                            rule='per point: strict majority of depth-consistent observations inside the 5-px-dilated instance mask; undecided -> segment majority',instances=rep)
