# GraspPlanner_V3_UR – OPT1 research candidate (2026-11-01)

**This is an opt-in experimental optimization, not an independently verified Full PASS improvement.**
The supplied SOURCE archive omits original manufacturer CAD/URDF and dataset inputs, so we could validate Python syntax, the deterministic selection algorithm, the semantic evidence logic, and offline baseline records, **but not an end-to-end 318-frame run**.

## What changed

1. `cleaning.py`: evidence-dominated semantic relabeling. A small minority of conflicting mask votes is permitted **only if** the object's support is strong and an independent depth-ray free-space contradiction is absent. Original zero-competitor policy remains available. **No blanket deletion** of label-0 points.
2. `geometry_planner.py`: opt-in collision-aware selection. Screen 2× the original diverse candidate pool with the same `target_clear` and `clear` gates, then retain the original 200/object/gripper budget with axial diversity. Reuse exact screening verdicts; no heuristic becomes a PASS. Since a wider search is used, total compute may increase.
3. `geometry_collision.py`: if a target or other object is a **watertight CAD solid**, optionally use the actual concave triangle mesh instead of a convex hull; non-watertight targets **always** fall back to the conservative hull. No artificial mesh repair, no unchecked PASS.
4. `geometry_config.py`: explicit parameters with historical defaults for compatibility. `configs/planner.yaml` opts into experimental settings; `configs/planner_baseline.yaml` reproduces the prior settings.
5. `scripts/evidence_ablation.py`: offline investigation of recorded occupancy witness points and independent semantic evidence.
6. `scripts/compare_runs.py`: aggregated experiment comparison and warnings against comparing rank-derived IDs as identical physical poses.
7. `tests/test_optimization.py`: automated tests for backward compatibility and gate-aware selection.

## Settings (experimental config)

- `relabel_max_competitor_fraction: 0.10` (historical: 0.0)
- `relabel_min_dominance_ratio: 5.0`
- `candidate_screen_multiplier: 2` (historical: 1)
- `candidates_per_object: 200` (unchanged)
- `prefer_exact_watertight_meshes: true` (historical: false)
- `environment_clearance_m: 0.002` (unchanged)
- `target_penetration_tolerance_m: 0.0005` (unchanged)
- `bbox_policy: evidence` (unchanged)

## Offline evidence investigation

Against the uploaded baseline of 2,400 candidates: 2,308 `observed_occupancy` failures, and **333** stored witness occurrences with strong object-mask support yet a small competing vote (50 distinct points). The number of **actual changed validation outcomes is unknown**. These are one recorded witness per failed candidate, not exhaustive collision lists. In particular, target-body geometry remains an independent major blocker.

## Full run on the user's Windows machine

Install the source patch **over a clone** of the user's existing `GraspPlanner_V3_UR` folder so the manufacturer assets remain available. Execute from clone root with full, known paths to the original dataset. The output folder must be fresh and empty.

```powershell
$base = 'C:\Users\v1nce\Desktop\ProjektGP'
$project = Join-Path $base 'GraspPlanner_V3_UR_OPT1'
$dataset = Join-Path $base 'GraspPlanner_V3_UR\data\0000'
$output = Join-Path $base 'GraspPlanner_V3_UR_OPT1_RESULTS'
Set-Location $project
python -m pytest -q tests/test_optimization.py
python -m grasp_planner.cli run `
    --dataset $dataset `
    --config (Join-Path $project 'configs\planner.yaml') `
    --gripper (Join-Path $project 'configs\grippers\2fg7.yaml') `
    --gripper (Join-Path $project 'configs\grippers\rg2.yaml') `
    --gripper (Join-Path $project 'configs\grippers\rg6.yaml') `
    --output $output
```

For a controlled A/B comparison use the original `GraspPlanner_V3_UR/results/all_candidates.json` and new `GraspPlanner_V3_UR_OPT1_RESULTS/all_candidates.json` with `scripts/compare_runs.py`. **Check the project dataset path first** because it is not included in the source archive.

## Integrity rules

- No changes to the numerical collision/penetration tolerances.
- A non-watertight mesh is **not** automatically called a watertight solid.
- The original baseline experiment and source files are not overwritten.
- `Full PASS` is never granted by an offline heuristic, a label vote, or a numerical score.
- Real robot arm IK, unobserved environment, and force/dynamics remain unverified; `executable=false`.
