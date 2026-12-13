from types import SimpleNamespace
import numpy as np, trimesh
from grasp_planner.geometry_config import GeometryConfig
from grasp_planner.pick_place_sim import carried_voxels, find_place


def test_carried_body_stops_at_its_support_but_keeps_what_rests_on_it():
    cell = .003
    body = trimesh.creation.box([.03, .03, .06]); body.apply_translation([0, 0, .03])   # filled to the table (z = 0)
    top = np.array([[x, y, .06] for x in np.arange(-.0165, .0166, .0015) for y in np.arange(-.0165, .0166, .0015)])   # covers the whole footprint
    cube_top = top - [0, 0, .02]          # a support observed 20 mm below the tool's top: the tool lies on it
    V, dropped = carried_voxels(body, top, cube_top, [0, 0, 1], cell)
    assert dropped > 0 and (V[:, 2] >= .04 - 1e-9).all()
    above = top + [0, 0, .02]             # something resting ON the tool: nothing is dropped
    V2, dropped2 = carried_voxels(body, top, above, [0, 0, 1], cell)
    assert dropped2 == 0 and len(V2) == len(body.voxelized(cell).fill().points)


def test_find_place_moves_aside_onto_observed_free_table():
    cfg = GeometryConfig(voxel_m=.003, environment_min_occupied_voxels=3)
    rad = .008
    V0 = np.array([[x, y, .005] for x in np.arange(-.01, .011, .003) for y in np.arange(-.01, .011, .003)])
    table = np.array([[x, y, 0.] for x in np.arange(-.15, .151, .004) for y in np.arange(-.15, .151, .004)])
    wall = np.array([[x, y, z] for x in np.arange(.02, .2, .003) for y in np.arange(-.2, .2, .003) for z in (.01, .03)])   # occupied +x half
    P = wall
    scene = SimpleNamespace(points=P, _unique_voxels=lambda idx: len(np.unique(np.floor(P[idx] / .003).astype(int), axis=0)) if len(idx) else 0)
    d, info = find_place(scene, table, V0, np.array([0, 0, 1.]), rad, cfg, .1)
    assert d is not None and d[0] <= 0                                      # not into the occupied +x side
    assert np.linalg.norm(d) >= .02                                         # really moved aside (no overlap with the old place)
    d2, info2 = find_place(scene, table[:1], V0, np.array([0, 0, 1.]), rad, cfg, .1)
    assert d2 is None                                                       # no observed table -> no place
