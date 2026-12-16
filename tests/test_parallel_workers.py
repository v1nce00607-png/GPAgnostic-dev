import pickle

import numpy as np
import trimesh

from grasp_planner.pipeline import _worker_init


def test_worker_init_rebuilds_pickled_trimesh_caches():
    """A pickled mesh carries an rtree cache that arrives empty; the worker must drop it (OPT6 failed on every candidate)."""
    m = trimesh.creation.box((.02, .03, .04)); q = np.array([[.05, 0, 0], [0, .05, 0]])
    ref = trimesh.proximity.closest_point(m, q)[1]          # builds and caches the rtree
    state = pickle.loads(pickle.dumps(dict(mesh=m)))
    _worker_init(state)
    assert np.array_equal(trimesh.proximity.closest_point(state['mesh'], q)[1], ref)
