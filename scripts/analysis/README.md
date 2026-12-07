# Offline analysis scripts (2026-12-03 – 12-04)

These are evaluation and diagnostic scripts behind the numbers in `docs/results/`. The CAD models are used here for EVALUATION ONLY, never for planning.

- **How to run:** from `source_code/`, with `PYTHONPATH=. .venv/Scripts/python.exe scripts/analysis/<script> <args>`.
- **Inputs:** run directories in `../runs/observed_<scene>_<round>`; the quick-round configs are in `../runs/cfg_<round>/`.

| Script | What it measures | Arguments |
|---|---|---|
| `hf_fetch.py` | downloads the Label Factory scenes (HF `KarolyArmin/Hand_tools`, revision 05317886) | see the file |
| `padtest.py` | pad-support contact: re-checks run candidates that passed environment but failed target_body | run, scene, gripper yaml, N |
| `supptest.py` | local support plane: target points and their distance to the CAD | run, scene, config |
| `retrytest.py` | bounded screening retry: joint pre-screen passes per batch | run, scene, gripper yaml, target |
| `realclose.py` | predicted real closure of PASS grasps on the CAD (are both pads on the tool?) | run, scene |
| `realclose_obs.py` | the same on the observed target points (planner-side) | run, scene |
| `obsclose.py` | the observed-closure check (extra closing sweep) on the PASS grasps of a run | run, scene, config |
| `obsclose2.py` | the same after the near-point mask vote | run, scene, config |
| `obsdiag.py` | what the extra closing sweep collides with (label, height, distance to the tool) | run, scene, config |
| `viz_edge.py` | 3-D HTML and annotated photo of the questioned edge points | scene, output dir |

Some of the analyses in the status documents were run inline and are not kept as files:

- the mask evidence versus lateral distance outside the CAD;
- the obstacle-plane comparison;
- the depth-residual statistics.

Their outputs are summarized in `docs/results/`.
