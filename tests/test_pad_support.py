import numpy as np,trimesh,yaml
from grasp_planner.ur_hardware import HardwareSpec,CADGripper
from grasp_planner.geometry_planner import pad_support,pad_support_samples

def test_pad_support_moves_contact_to_bump_under_pad():
    # 30 mm wide block (X = jaw axis) with a 2 mm bump on +X inside the RG2 pad rectangle: the flat pad first
    # touches the bump, so width -> 32 mm and the TCP shifts +1 mm; the ray contact (block face) is not used.
    g=CADGripper(HardwareSpec.model_validate(yaml.safe_load(open('configs/grippers/rg2.yaml'))))
    q=g.joint(.03);fk=g.fk(q);_,tcp,_=g.contact_geometry(q);fp=g.pad_footprints()
    n=next(k for k in fp if (np.linalg.inv(tcp)@fk[k])[0,3]>0);t=np.linalg.inv(tcp)@fk[n]
    y0,z0=t[1,3]+fp[n]['u0'],t[2,3]+fp[n]['v0']
    block=trimesh.creation.box([.03,.2,.2])
    bump=trimesh.creation.box([.002,.004,.004]);bump.apply_translation([.016,y0,z0])
    mesh=trimesh.util.concatenate([block,bump])
    c=dict(T=np.eye(4),width=.03,contacts=np.array([[.015,0,0],[-.015,0,0]]),normals=np.array([[1.,0,0],[-1,0,0]]),faces=[0,0],fit=[1.,1.])
    out=pad_support(c,g,*pad_support_samples(mesh,.0005))
    assert out is not None
    assert abs(out['width']-.032)<6e-4 and abs(out['T'][0,3]-.001)<4e-4
    assert out['contacts'][0][0]>.0165   # +X contact is on the bump


def test_observed_first_touch_closes_past_the_inflated_plan():
    # Observed tool: 30 mm wide slab of points centred on the TCP, planned (inflated) aperture 40 mm.
    # The real jaws keep closing until a pad touches it: first touch = hold = 30 mm, extra closing 10 mm.
    # Shifted 3 mm off-centre: first touch at 2*18 = 36 mm (one pad), hold still 30 mm.
    from scipy.spatial import cKDTree
    from grasp_planner.geometry_planner import observed_first_touch
    g=CADGripper(HardwareSpec.model_validate(yaml.safe_load(open('configs/grippers/rg2.yaml'))))
    q=g.joint(.04);_,tcp,_=g.contact_geometry(q);M=np.linalg.inv(tcp)        # world == planned TCP frame
    y,z=np.meshgrid(np.linspace(-.05,.05,101),np.linspace(-.05,.05,101));y,z=y.ravel(),z.ravel()
    for off,first in [(0.,.03),(.003,.036)]:
        P=np.vstack([np.column_stack([np.full_like(y,s*.015+off),y,z]) for s in (-1,1)])
        r=observed_first_touch(g,M,q,P,cKDTree(P))
        assert 'reason' not in r and abs(r['hold_width_m']-.03)<1e-6
        assert abs(r['first_touch_aperture_m']-first)<2e-3 and r['extra_closing_m']>0
    r=observed_first_touch(g,M,q,P[:len(P)//2],cKDTree(P[:len(P)//2]))       # nothing under one pad
    assert r['reason']=='no observed target point under a pad'
