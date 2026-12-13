from types import SimpleNamespace
import numpy as np,pytest,trimesh
from fastapi.testclient import TestClient
from grasp_planner.models import check,verdict,pose
from grasp_planner.geometry_config import GeometryConfig
from grasp_planner.geometry_planner import GATES
from grasp_planner.ur_hardware import CADGripper,HardwareSpec,Part
from grasp_planner.geometry_collision import Scene,swept
from grasp_planner.cleaning import preprocess
from grasp_planner.trajectory import timed_path

@pytest.mark.parametrize('model',['2fg7','rg2','rg6'])
def test_manufacturer_fk_contact_and_limits(model):
    g=CADGripper(HardwareSpec(model=model))
    for w in np.linspace(.01,g.width_limits[1]-.001,5):
        q=g.joint(w);actual,_,_=g.contact_geometry(q)
        assert abs(actual-w)<1e-7
        assert g.self_collision(q)['status']=='PASS'
    with pytest.raises(ValueError):g.joint(g.width_limits[1]+.001)

@pytest.mark.parametrize('model',['2fg7','rg2','rg6'])
def test_convex_fallback_covers_original(model):
    g=CADGripper(HardwareSpec(model=model))
    for raw,hull in g.links.values():
        v=raw.vertices[::max(1,len(raw.vertices)//300)]
        assert np.max(v@hull.face_normals.T-np.sum(hull.triangles_center*hull.face_normals,axis=1))<1e-7

@pytest.mark.parametrize('s',['FAIL','UNVERIFIED','HELD',None,''])
def test_no_unchecked_pass(s):
    checks={k:check(True) for k in GATES};checks['environment']={'status':s}
    assert verdict(checks,GATES)!='PASS'

def test_missing_gate_is_unverified():
    assert verdict({'environment':check(True)},GATES)=='UNVERIFIED'

def test_config_rejects_dynamics_and_invalid_geometry():
    with pytest.raises(ValueError):GeometryConfig(mass=1)
    with pytest.raises(ValueError):GeometryConfig(tilt_degrees=[90])
    with pytest.raises(ValueError):HardwareSpec(model='imaginary')
    with pytest.raises(ValueError):HardwareSpec(contact_inset_m=-1)

def scene(points):
    cfg=GeometryConfig(voxel_m=.002,sensor_uncertainty_m=.001)
    target=trimesh.creation.box(extents=[.02,.02,.02]);target.apply_translation([.3,0,.1])
    obj=SimpleNamespace(id=1,name='test',mesh=target)
    rec=SimpleNamespace(points=np.array(points).reshape(-1,3),labels=np.zeros(len(points),int),plane=np.array([0,0,1,0]))
    return Scene(SimpleNamespace(objects=[obj]),rec,obj,cfg)

def part(center):
    m=trimesh.creation.box(extents=[.01,.01,.01]);return Part('control',m,m,pose(np.eye(3),center))

def test_observed_collision_and_free_control():
    s=scene([[0,0,.1]])
    assert s.clear([part([0,0,.1])])['status']=='FAIL'
    assert s.clear([part([.1,0,.1])])['status']=='PASS'
    assert s.clear([part([.1,0,0])])['status']=='FAIL'

def test_swept_obstacle_between_free_endpoints():
    s=scene([[0,0,.1]]);a=part([-.05,0,.1]);b=part([.05,0,.1])
    assert s.clear([a])['status']==s.clear([b])['status']=='PASS'
    assert s.clear([swept(a,b)])['status']=='FAIL'

def test_solid_containment_is_collision():
    assert scene([]).target_clear([part([.3,0,.1])])['status']=='FAIL'

def test_mask_border_excluded_and_depth_jump():
    depth=np.ones((20,20));mask=np.zeros((20,20),int);mask[5:15,5:15]=1
    good,lab,_=preprocess(depth,mask,GeometryConfig())
    assert not good[5,8] and good[8,8] and lab[8,8]==1
    depth[:,10:]=2;good,_,_=preprocess(depth,mask,GeometryConfig())
    assert not good[2,9] and good[2,2]

def test_quintic_limits():
    rows=timed_path([[0,0,0],[.1,.2,.1]],np.eye(3),.08,.3,.005)
    assert max(np.linalg.norm(r['velocity_world_m_s']) for r in rows)<=.080001
    assert max(np.linalg.norm(r['acceleration_world_m_s2']) for r in rows)<=.300001
    assert np.allclose(rows[-1]['position_world_m'],[.1,.2,.1])

def test_api_rejects_unknown_and_missing_dataset(tmp_path,monkeypatch):
    from grasp_planner.api import app
    monkeypatch.setenv('GRASP_DATA_ROOT',str(tmp_path));c=TestClient(app)
    assert c.get('/health').status_code==200
    assert c.post('/v3/grippers/validate',json={'model':'fake'}).status_code==422
    assert c.post('/v3/plan',json={'grippers':[{'model':'2fg7'}]}).status_code==404
    assert c.get('/v3/jobs/not-a-uuid').status_code==400

@pytest.mark.parametrize('model',['rg2','rg6'])
def test_curved_sweep_encloses_intermediate_fk(model):
 g=CADGripper(HardwareSpec(model=model));qa=.7;qb=.74;eps=(qb-qa)**2/8
 covers=[swept(a,b,eps).mesh() for a,b in zip(g.parts(np.eye(4),qa),g.parts(np.eye(4),qb))]
 for q in np.linspace(qa,qb,7):
  for p,m in zip(g.parts(np.eye(4),q),covers):
   v=p.mesh().vertices;offset=np.sum(m.triangles_center*m.face_normals,axis=1);assert np.max(v@m.face_normals.T-offset)<1e-7

def test_zip_path_traversal_rejected(tmp_path):
 import zipfile,importlib.util
 from pathlib import Path
 path=Path(__file__).resolve().parents[1]/'scripts/prepare_data.py';spec=importlib.util.spec_from_file_location('prepare',path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);archive=tmp_path/'bad.zip'
 with zipfile.ZipFile(archive,'w') as z:z.writestr('../outside.txt','bad')
 with pytest.raises(ValueError):mod.safe_extract(archive,tmp_path/'out')


def test_approach_final_scene_only_for_goal_and_last_edge():
    """approach_attached_points (2026-12-09): the rim scene is used for the goal pose and the edge ENDING at the
    grasp pose only; every earlier edge stays on the full scene, and a full-scene failure there still fails."""
    import numpy as np
    from types import SimpleNamespace
    from grasp_planner.geometry_planner import approach
    from grasp_planner.geometry_config import GeometryConfig

    class S:
        def __init__(self, tag, fail_edges=()):
            self.tag, self.fail, self.log = tag, set(fail_edges), []
        def clear(self, parts, **k):
            self.log.append('goal'); return dict(status='PASS')
        def translation(self, g, a, b, q, **k):
            last = np.allclose(b, M); self.log.append('last' if last else 'early')
            return dict(status='FAIL' if ('last' if last else 'early') in self.fail else 'PASS')
    M = np.eye(4); M[:3, 3] = [.1, 0, .2]
    g = SimpleNamespace(contact_geometry=lambda q: (0., np.eye(4), None), parts=lambda M, q: [])
    cfg = GeometryConfig(opt5_enabled=False, opt7_rrt_enabled=False)
    full, rim = S('full', fail_edges={'last'}), S('rim')
    t = approach(full, g, M, 0., cfg, np.eye(4), np.eye(4), final_scene=rim)
    assert t['status'] == 'PASS' and rim.log == ['goal', 'last'] and full.log == []   # direct path: one edge, the last
    full, rim = S('full', fail_edges={'last'}), S('rim')
    assert approach(full, g, M, 0., cfg, np.eye(4), np.eye(4))['status'] == 'FAIL'    # without final_scene: unchanged
    full, rim = S('full'), S('rim', fail_edges={'last'})   # direct path fails -> corridors [a, b, M] are tried
    t = approach(full, g, M, 0., cfg, np.eye(4), np.eye(4), final_scene=rim)
    assert t['status'] == 'FAIL' and 'early' in full.log and 'last' not in full.log and 'early' not in rim.log

def test_pad_inset_rejects_edge_only_support():
    from scipy.spatial import cKDTree
    from grasp_planner.geometry_planner import observed_first_touch
    g=CADGripper(HardwareSpec(model='2fg7'));q=g.joint(.03);fk=g.fk(q);_,tcp,_=g.contact_geometry(q)
    def patch(dv):   # 3x3 mm target strips under both pads, offset dv along the pad's long axis from its centre
        pts=[]
        for n,f in g.pad_footprints().items():
            t=np.linalg.inv(tcp)@fk[n];side=1 if t[0,3]>0 else -1
            for a in np.linspace(-.0015,.0015,4):
                for b in np.linspace(-.0015,.0015,4):pts.append([side*.01,t[1,3]+f['u0']+a,t[2,3]+f['v0']+dv+b])
        P=np.array(pts);return P@tcp[:3,:3].T+tcp[:3,3]   # TCP frame -> mount frame (M = identity)
    hz=min(f['hz'] for f in g.pad_footprints().values())
    for dv,ok_inset in ((0.,True),(hz-.0005,False)):
        P=patch(dv);tree=cKDTree(P)
        assert 'reason' not in observed_first_touch(g,np.eye(4),q,P,tree)
        assert ('reason' not in observed_first_touch(g,np.eye(4),q,P,tree,inset=.004))==ok_inset

def test_lift_check_hits_only_what_is_above_the_carried_tool():
    from grasp_planner.geometry_planner import lift_check
    cfg=GeometryConfig(voxel_m=.003,environment_min_occupied_voxels=3)
    g=CADGripper(HardwareSpec(model='rg2'));q=g.joint(.03);M=np.eye(4);M[:3,3]=[0,0,.5]   # gripper far above: its sweep is not the subject
    body=trimesh.creation.box([.04,.02,.01]);body.apply_translation([0,0,.005])           # tool on the table (z up)
    def scene(P):
        P=np.asarray(P,float)
        return SimpleNamespace(points=P,labels=np.zeros(len(P),int),clear=lambda parts:check(True),
                               _unique_voxels=lambda idx:len(np.unique(np.floor(P[idx]/.003).astype(int),axis=0)) if len(idx) else 0)
    grid=lambda c:[np.add(c,[a,b,0]) for a in (-.006,0,.006) for b in (-.006,0,.006)]
    above=scene(grid([0,0,.025]));beside=scene(grid([.04,0,.005]));below=scene(grid([0,0,-.004]))
    assert lift_check(above,g,M,q,body,[0,0,1],.03,cfg)['status']=='FAIL'          # something resting 15 mm above the tool
    assert lift_check(above,g,M,q,body,[0,0,1],.005,cfg)['status']=='PASS'         # ... but out of reach of a 5 mm lift
    assert lift_check(beside,g,M,q,body,[0,0,1],.03,cfg)['status']=='PASS'
    assert lift_check(below,g,M,q,body,[0,0,1],.03,cfg)['status']=='PASS'
    over_edge=scene(grid([.04,0,.025]))   # above, but laterally beyond the tool's footprint + margin
    assert lift_check(over_edge,g,M,q,body,[0,0,1],.03,cfg)['status']=='PASS'
    assert lift_check(over_edge,g,M,q,body,[0,0,1],.03,cfg,shift=[.02,0,0])['status']=='FAIL'   # the closing push moves the tool under it

def test_first_touch_patch_and_push():
    from scipy.spatial import cKDTree
    from grasp_planner.geometry_planner import observed_first_touch
    g=CADGripper(HardwareSpec(model='2fg7'));q=g.joint(.03);fk=g.fk(q);_,tcp,_=g.contact_geometry(q);pts=[]
    for n,f in g.pad_footprints().items():
        t=np.linalg.inv(tcp)@fk[n];side=1 if t[0,3]>0 else -1
        for a in (-.002,.002):
            for b in (-.002,.002):pts.append([side*(.01 if side>0 else .006),t[1,3]+f['u0']+a,t[2,3]+f['v0']+b])
    P=np.array(pts)@tcp[:3,:3].T+tcp[:3,3];r=observed_first_touch(g,np.eye(4),q,P,cKDTree(P),band=.001)
    assert abs(r['object_shift_tcp_x_m']-(-.002))<1e-6                       # + side touches first, pushes the tool to -X
    assert np.allclose(r['patch_mean_radius_m'],np.hypot(.002,.002),atol=1e-6)
