"""pytest plugin: run tests/test_results.py against an existing result directory without editing the test.

    RESULTS_ROOT=<dir with summary.json, all_candidates.json, ...> PYTHONPATH=.;scripts \
        python -m pytest tests/test_results.py -p pytest_results_root
(test_results.py hard-codes <repo>/results, which is not shipped in this source tree.)
"""
import os,pathlib

def pytest_collection_modifyitems(items):
    root=os.environ.get('RESULTS_ROOT')
    if not root:return
    for it in items:
        if it.module.__name__.endswith('test_results'):it.module.ROOT=pathlib.Path(root)
