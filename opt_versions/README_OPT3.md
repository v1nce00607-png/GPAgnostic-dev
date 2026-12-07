# OPT3: depth-confirmed occupancy cleanup, collision-aware candidate selection, localized pad contact

This is an experimental code update for GraspPlanner_V3_UR. It is NOT proof
of actual robot grasp execution, physics, watertightness or ground-truth solids.

## New code paths

1. `cleaning.py` probes **all elevated zero-label background voxels** in the
   reconstructed support-plane coordinate system. A point is deleted only if
   at least 8 independent sampled frames indicate free space, free votes are
   > 4 x occupied votes, and it lacks robust object-mask support. Purely
   visual "floating" classification, SOR or DBSCAN alone never deletes it.
   The new `floating_probe`, `floating_candidate`, `floating_deleted` arrays
   are written to `filter_evidence.npz`; counts are in `filter_audit.json`.
   The old `bbox_policy: evidence` is preserved.

2. `geometry_planner.py` still validates the same 10 geometric gates. When
   `target_body_clearance_ranking: true`, it ranks candidate families using
   verified target/environment gate outcomes plus non-pad OEM link separation
   from the *original CAD surface* (ranking ONLY, not an occupancy claim).
   For joint-static PASS candidates it can precheck a straight, fully-open
   approach sweep (also only a ranking hint); final approach validation remains.

3. `geometry_collision.py` defaults to historical strict convex-hull target
   collision. Opt-in `target_contact_policy: local_pad_witness` only exempts a
   fingertip (never an arm/body link) if **all** convex and original CAD FCL
   contact witnesses are within the proposed contact regions, at <= 0.5 mm
   depth, and the original CAD and OEM fingertip surfaces both match the
   proposed contacts. Deep/unlocalized overlaps stay FAIL. All untouched
   target and environment gates, support plane and continuous checks remain.
   For open CAD, these checks still rely on the original surface assumption;
   a PASS does not establish watertight-solid nonpenetration.

4. `geometry_report.py` explicitly encodes `plotly.min.js` as UTF-8 to prevent
   the Windows cp1250 failure observed during OPT1.

The OPT3 YAML config enables the three new policies. Source configuration
class defaults remain backward compatible (`floating_policy: off`,
`target_contact_policy: convex_strict`).

## Procedure

- Make a **new** copy of the fully working OPT1 project. Keep CAD, gripper
  assets, RGB-D dataset, original baseline, and OPT1 output unchanged.
- Extract `GraspPlanner_OPT3_PATCH.zip` over that NEW copy only.
- Run `pytest` on `tests/test_opt3.py`, `tests/test_optimization.py`, and
  `tests/test_opt2_local_refinement.py`.
- Execute `python -X utf8 -m grasp_planner.cli run --dataset ... --config
  configs/planner.yaml --gripper ... --output ...` with the original capture.
- Run `scripts/opt3_metrics.py` and `scripts/compare_runs.py` against OPT1.
- If no joint-static PASS, investigate exact recorded contact witnesses and
  CAD component repair; never reclassify FAIL to PASS by dropping obstacles.

## Known limitations

- The packaged patch cannot be integration-tested against manufacturer URDF/STL
  or the full 318 camera frames here; the Windows run is the actual experiment.
- Uncertain visible points may be retained if free-space evidence is lacking.
  This is intentional.
- OPT3's contact gate is an explicit *alternative model assumption* to the
  original convex-hull target gate; compare counts in separated model classes.
- Collision witnesses are model-relative; "more PASS" cannot alone show a
  lower false-positive rate.
