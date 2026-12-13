from pathlib import Path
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


def test_space_carving_opens_space_under_raised_slab():
    """A 60x40x5 mm slab 20 mm above the table, observed by its top points only. The table-filled solid fills the
    20 mm gap; oblique depth views (ray-cast) see the table under its edges, so that fill is carved. Every observed
    point stays inside the carved solid, and a view that only sees the slab top carves nothing below it."""
    import numpy as np, trimesh
    from grasp_planner.object_init import occlusion_filled_solid, FreeSpace
    rng = np.random.default_rng(0); plane = np.array([0., 0, 1, 0]); cell = .003
    slab = trimesh.creation.box(extents=[.06, .04, .005]); slab.apply_translation([0, 0, .0225])
    table = trimesh.creation.box(extents=[.6, .6, .01]); table.apply_translation([0, 0, -.005])
    world = trimesh.util.concatenate([slab, table])
    pts = np.column_stack([rng.uniform(-.03, .03, 3000), rng.uniform(-.02, .02, 3000), np.full(3000, .025)])
    K = np.array([[200., 0, 80], [0, 200., 60], [0, 0, 1]])
    def view(eye):
        z = -np.asarray(eye) / np.linalg.norm(eye); x = np.cross([0, 0, 1], z); x /= np.linalg.norm(x); y = np.cross(z, x)
        R = np.column_stack([x, y, z]); T = np.eye(4); T[:3, :3] = R.T; T[:3, 3] = -R.T @ eye
        v, u = np.mgrid[0:120, 0:160]; d = np.column_stack([(u.ravel() - 80) / 200, (v.ravel() - 60) / 200, np.ones(u.size)])
        loc, ray, _ = world.ray.intersects_location(np.tile(eye, (len(d), 1)), d @ R.T, multiple_hits=False)
        depth = np.zeros(u.size); depth[ray] = (loc - eye) @ z
        return T, depth.reshape(120, 160)
    full, _ = occlusion_filled_solid(pts, plane, cell, .003)
    fs = FreeSpace(cell, .0005, .01)
    for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        T, D = view(np.array([.25 * np.cos(a), .25 * np.sin(a), .12])); fs.add(T, K, D, 1)
    carved, info = occlusion_filled_solid(pts, plane, cell, .003, free=fs)
    assert info['carved_samples'] > 0 and carved.is_watertight
    assert carved.volume < .6 * full.volume
    assert (trimesh.proximity.signed_distance(carved, pts[::10]) > -1e-3).all()   # observed points stay inside
    top_only = FreeSpace(cell, .0005, .01); T, D = view(np.array([0., 1e-4, .3])); top_only.add(T, K, D, 1); top_only.add(T, K, D, 1)
    c2, i2 = occlusion_filled_solid(pts, plane, cell, .003, free=top_only)
    under_mid, under_edge = [[0, 0, .01]], [[.022, 0, .008]]
    assert c2.contains(under_mid)[0] and c2.contains(under_edge)[0]   # straight down: the gap under the slab is hidden
    assert full.contains(under_edge)[0] and not carved.contains(under_edge)[0]   # oblique views see under the edge


def test_alignment_observed_signed_counts_only_points_outside():
    """Observed mode: points deep INSIDE their own solid (fill) are consistent; points outside beyond half a cell
    diagonal are not. The Q2 unsigned median would fail the first case (median depth 10 mm > 8 mm)."""
    import numpy as np, trimesh
    from grasp_planner.reconstruction import alignment
    box = trimesh.creation.box(extents=[.06, .06, .04]); box.apply_translation([0, 0, .02])
    cfg = GeometryConfig(voxel_m=.003, alignment_observed_signed=True)
    o = SimpleNamespace(id=1, name='t', mesh=box, source='observed')
    def run(p):
        rec = SimpleNamespace(points=np.asarray(p, float), labels=np.ones(len(p), int))
        return alignment(SimpleNamespace(objects=[o]), rec, cfg)['t']['status']
    rng = np.random.default_rng(0)
    inside = np.column_stack([rng.uniform(-.02, .02, 500), rng.uniform(-.02, .02, 500), rng.uniform(.005, .03, 500)])
    assert run(inside) == 'PASS'
    assert run(inside + [0, 0, .03]) == 'FAIL'   # most points 0-20 mm above the solid's top
    # depth noise: 10 % of points 4 mm below the base (p95 outside = 4 mm > 2.6 mm discretization limit)
    low = inside.copy(); low[:50, 2] = -.004
    assert run(low) == 'FAIL'   # no depth-error report -> e = 0, discretization limit only
    root = Path(__file__).parent / '_lf_tmp'; rp = root / 'reconstruction/metric_alignment'; rp.mkdir(parents=True, exist_ok=True)
    (rp / 'depth_scale_report.json').write_text('{"median_absolute_depth_error_m": 0.002}')
    try:
        st = alignment(SimpleNamespace(objects=[o], root=root), SimpleNamespace(points=low, labels=np.ones(len(low), int)), cfg)['t']
        assert st['status'] == 'PASS' and abs(st['limit_p95_m'] - (np.sqrt(3) / 2 * .003 + 1.6449 * 1.4826 * .002)) < 1e-5
    finally:
        import shutil; shutil.rmtree(root)


def test_mass_interval_is_capped_by_the_operating_envelope():
    import trimesh
    from grasp_planner.object_init import characterize
    box = trimesh.creation.box((.1, .05, .05)); box.apply_translation((0, 0, .025))   # 250 cm^3 -> 0.225..2.0 kg
    pts = np.asarray(box.sample(2000, seed=0)); plane = np.array([0., 0, 1, 0])
    m = lambda **k: characterize(box, pts, plane, .003, GeometryConfig(**k))[1]['mass_kg']
    assert np.allclose(m()['interval'], [.225, 2.0])
    capped = m(object_mass_max_kg=1.)
    assert np.allclose(capped['interval'], [.225, 1.0]) and not capped['above_envelope'] and 'capped' in capped['assumptions']
    assert m(object_mass_max_kg=.1)['above_envelope']
