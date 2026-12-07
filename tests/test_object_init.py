"""CAD-independent object initialization on a synthetic table + tool scene (no dataset needed)."""
from types import SimpleNamespace
import numpy as np
from grasp_planner.geometry_config import GeometryConfig
from grasp_planner.object_init import initialize_observed_objects

def scene(rng,h=.003,sigma=.002):
    g=np.mgrid[-.15:.15:h,-.15:.15:h].reshape(2,-1).T
    table=np.column_stack([g,rng.normal(0,sigma,len(g))])
    table=table[~((np.abs(table[:,0])<.06)&(np.abs(table[:,1])<.0125))]
    bx=np.mgrid[-.06:.06:h,-.0125:.0125:h].reshape(2,-1).T                    # 120 x 25 x 18 mm tool
    top=np.column_stack([bx,.018+rng.normal(0,.001,len(bx))])
    side=[np.column_stack([np.full(10,x),np.full(10,y),np.linspace(.002,.018,10)]) for x in (-.06,.06) for y in np.arange(-.0125,.0125,h)]
    P=np.vstack([table,top,*side])
    return SimpleNamespace(points=P,counts=np.full(len(P),20),plane=np.array([0,0,1,0.]))

def cfg():
    return GeometryConfig(object_source='observed',workspace_bounds_m=[[-.2,-.2,-.05],[.2,.2,.3]])

def test_one_watertight_conservative_object_with_derived_parameters():
    rec=scene(np.random.default_rng(0));labels,objs,rep=initialize_observed_objects(rec,cfg())
    p={r['name']:r for r in rep['parameters']}
    assert abs(p['plane_sigma_m']['value']-.002)<.0004                       # noise recovered from below-plane points
    assert len(objs)==1 and objs[0].source=='observed' and objs[0].mesh.is_watertight
    o=objs[0];ext=np.sort(o.audit['properties']['extents_m']['value'])
    assert np.all(ext>=np.sort([.12,.025,.018])-1e-3)                         # never smaller than the true tool
    assert np.all(ext<=np.sort([.12,.025,.018])+.012)                          # bias bounded (~cells per side)
    R=o.T[:3,:3];assert np.allclose(R.T@R,np.eye(3)) and abs(np.linalg.det(R)-1)<1e-9
    assert o.audit['cad_used'] is False and o.audit['annotations_used'] is False
    m=o.audit['properties']['mass_kg'];assert m['source']=='assumed' and m['interval'][0]<m['interval'][1]
    assert set(np.unique(labels))=={0,1}

def test_table_only_gives_no_object_instead_of_a_fake_one():
    rng=np.random.default_rng(1);g=np.mgrid[-.15:.15:.003,-.15:.15:.003].reshape(2,-1).T
    P=np.column_stack([g,rng.normal(0,.002,len(g))])
    rec=SimpleNamespace(points=P,counts=np.full(len(P),20),plane=np.array([0,0,1,0.]))
    _,objs,rep=initialize_observed_objects(rec,cfg())
    assert objs==[]

def test_solid_top_is_continuous_and_conservative():
    # Top never below the measured max; over-estimate <= max_a[(a+b)/(a+.5+b)-a] = 0.172 cell (b=0.0858), not a full cell.
    from grasp_planner.object_init import occlusion_filled_solid
    rng=np.random.default_rng(1);cell=.003
    for top in (.0100,.0112,.0124,.0131):
        xy=rng.uniform(0,.03,(3000,2));pts=np.column_stack([xy,rng.uniform(0,top,3000)]);pts[0,2]=top
        mesh,_=occlusion_filled_solid(pts,np.array([0,0,1.,0]),cell)
        assert mesh.is_watertight and top-1e-9<=mesh.bounds[1,2]<=top+.18*cell

def test_smooth_envelope_contains_points_and_is_bounded():
    # Diagonal bar (staircase-prone): every observed point inside/on the solid; lateral excess <= r+b+cell.
    import trimesh
    from scipy.spatial import cKDTree
    from grasp_planner.object_init import occlusion_filled_solid
    rng=np.random.default_rng(2);cell=.003;r=.0025
    t=rng.uniform(0,.1,4000);w=rng.uniform(-.006,.006,4000)
    pts=np.column_stack([t*np.cos(.6)-w*np.sin(.6),t*np.sin(.6)+w*np.cos(.6),rng.uniform(0,.012,4000)])
    mesh,_=occlusion_filled_solid(pts,np.array([0,0,1.,0]),cell,r)
    assert mesh.is_watertight
    assert np.all(trimesh.proximity.signed_distance(mesh,pts[::20])>=-1e-6)
    d=cKDTree(pts[:,:2]).query(mesh.vertices[:,:2])[0]
    assert d.max()<=r+(1.5-np.sqrt(2))*cell+cell


def test_local_support_plane_splits_tool_from_box_top():
    # Tool (60x20x15 mm) lying on a 50 mm high box top; the table is far below. The box top is found as the
    # support, its points (and the tool's within t_s of it) are removed, the table is never chosen.
    from grasp_planner.object_init import local_support_plane
    from grasp_planner.geometry_config import GeometryConfig
    rng=np.random.default_rng(0);s=.0015
    g=lambda a,b,c,d:np.column_stack([rng.uniform(a,b,4000),rng.uniform(c,d,4000)])
    table=np.column_stack([g(-.2,.2,-.2,.2),rng.normal(0,s,4000)])
    top=np.column_stack([g(-.05,.05,-.05,.05),.05+rng.normal(0,s,4000)])
    tool=np.column_stack([g(-.03,.03,-.01,.01),.065+rng.normal(0,s,4000)])
    side=np.column_stack([rng.uniform(-.03,.03,800),np.full(800,.01),rng.uniform(.05,.065,800)])
    P=np.vstack([table,top,tool,side]);own=np.arange(8000,len(P))
    cfg=GeometryConfig()
    prm=dict(dbscan_eps_m=.008,dbscan_min_samples=10,object_height_threshold_m=2.33*s)
    r=local_support_plane(P,own,np.array([0,0,1.,0]),prm,cfg)
    # tilt from a ~20 mm wide contact band with 1.5 mm noise: sd ~1 deg -> 5 deg is ~3 sd
    assert r is not None and abs(r['height_above_table_m']-.05)<.002 and r['tilt_deg']<5
    keep=r['keep'];hz=P[own,2]
    # removal is measured from the FITTED plane: allow its tilt over the 30 mm half-length (<= 2.6 mm at 5 deg)
    assert keep[hz>.06].all() and not keep[hz<.05+r['threshold_m']-.03*np.tan(np.radians(r['tilt_deg']))].any()

def test_restrict_tolerance_keeps_other_segments_exact():
    import numpy as np
    from grasp_planner.object_init import restrict_tolerance
    # segment 1 = tool (exact majority instance 1), segment 2 = box (exact majority 0), segl 0 = unsegmented
    segl = np.array([1, 1, 1, 2, 2, 2, 0, 0])
    exact = np.array([1, 1, -1, 0, 0, 0, 0, -1])
    tol = np.array([1, 1, 1, 1, 0, 0, 1, 1])      # tolerance pulls one box point and both unsegmented points to 1
    m, n = restrict_tolerance(tol, exact, segl)
    assert m.tolist() == [1, 1, 1, 0, 0, 0, 1, 1] and n == 1


def test_mass_model_leaning_slab_com_and_noise():
    """A 120x30x10 mm slab leaning from the table (h=0) up to 60 mm: the table-filled solid pulls the COM towards
    the raised end; the mass model fills each section only down to its lowest point. A stray return far above
    the slab is DBSCAN noise and must not raise a column."""
    import numpy as np
    from grasp_planner.object_init import occlusion_filled_solid, mass_model
    rng = np.random.default_rng(0); plane = np.array([0., 0, 1, 0]); cell = .003
    x = rng.uniform(0, .12, 6000); y = rng.uniform(-.015, .015, 6000); w = rng.uniform(0, .01, 6000)
    pts = np.column_stack([x, y, x * .5 + w])                       # slab bottom at h = x/2, 10 mm thick
    true = np.array([.06, 0, .03 + .005])
    fill, _ = occlusion_filled_solid(pts, plane, cell, .003)
    noisy = np.vstack([pts, [[.03, 0, .12]]])
    mm, info = mass_model(noisy, plane, cell, .003, .006, 5, .004)
    assert info['isolated_points_dropped'] >= 1 and info['sections_above_base'] > 5
    assert np.linalg.norm(mm.center_mass[:2] - true[:2]) < .006 < np.linalg.norm(fill.center_mass[:2] - true[:2])
    assert mm.volume < .6 * fill.volume
