# OPT7 — penetration depth, RRT-Connect approach, 180°/jaw-shift diagnostics

Built on OPT6 (copy; the original `03_OPT6_LATEST_SOURCE` is untouched). **No gate, tolerance, CAD or RGB-D occupancy is changed; all new features are OFF by default** (`configs/planner_opt7.yaml` turns them on).

| Item | Where | Effect on verdicts |
|---|---|---|
| Target penetration depth | `geometry_collision.witness_summary`, `target_clear` failures add `penetration_depth_m`, `penetration_witness_world_m` | none (extra keys only) |
| RRT-Connect approach | `approach_rrt.py`, `geometry_planner._rrt_approach`, flag `opt7_rrt_enabled` | only runs after EVERY deterministic corridor failed and the goal pose already passed; each final edge is re-validated by `Scene.translation` (same swept-convex checker); fixed orientation, open gripper |
| 180° twin + jaw-axis shift scan | `opt7_diagnostics.py`, flag `opt7_diagnostics_enabled`, stored as `opt7_diagnostics` | none (report-only; `grasp_valid: false`) |
| Post-hoc audit | `scripts/opt7_audit.py --candidates all_candidates.json --output DIR` | read-only |

## Findings that motivated it (measured, see `audits/OPT4_posthoc/OPT7_audit.md`)
- All 988 exact 180° twin pairs in the OPT4 run have identical target/environment status → flipping does not create new PASS in that data.
- Packaged OEM collision geometry is **not** flip-symmetric (Hausdorff 10–13 mm, p95 ≈ 4 mm, all three grippers), so the twin is not a guaranteed duplicate.
- `target_clear` stops at the first failing link. On the real 2FG7 CAD with a wide target both fingers collide but only `right_fingertip_link` is reported: the "right finger dominates" statistic (1993 vs 138) is at least partly check order. `opt7_diagnostics.colliding_links` lists every colliding link to settle this on the full dataset.
- TCP is exactly at the contact midpoint (0 mm): closing is symmetric by construction; an "asymmetric opening" is only meaningful as an OPEN-state staging offset (scanned, report-only).

## Verification
`tests/test_opt7.py` (21 tests: depth against analytic overlap on box and real 2FG7, RRT around a wall / determinism / budget / fail-closed, `approach()` with and without RRT, RRT not used when a corridor passes and never rescues a failed goal, diagnostics don't change any gate status, planner smoke + JSON). Full suite: 91 passed, 5 skipped, 3 failed — the 3 failures are the pre-existing `test_results.py` tests that need the bundled `results/` folder (also failing on unmodified OPT6).

## NOT verified
Not run on the real `0000` capture (318 RGB-D frames, CAD objects and fusion cache are not on this machine). Whether RRT-Connect or the diagnostics change any real candidate outcome is unknown until that run: the 0 joint PASS today comes from target_body/environment, upstream of `approach`. Robot arm / IK / dynamics remain unmodelled.


## Update (CAD model, collision-aware goal search, removed 180-degree rule)

- **Target model** (`target_body_model: repaired_solid | convex_decomposition`, `grasp_planner/cad_repair.py`): open/non-manifold CAD -> audited watertight solid (voxel fill; refuses shells with holes larger than the closing radius) and optional CoACD convex parts. Audits (coverage of the original surface, deviation, volumes) are stored per candidate as `target_model_audit`. Conditional on this reconstruction.
- **Collision-aware goal search** (`opt7_goal_collision_aware`): after the OPT6 contact-only search, a bounded second search moves mount XYZ, aperture and a roll about the jaw axis (default +-10 deg) to reduce target penetration (using the gate's own allowed-pad-contact rule) and the environment-clearance deficit while keeping both pad contacts. It only proposes poses; the unmodified gates decide. Starts with penetration above `opt7_goal_collision_skip_depth_m` are skipped.
- **Fix:** a failed goal search used to force `contact_geometry` FAIL, so a larger `opt6_goal_attempts_per_object` LOWERED PASS counts (119 -> 61 on `0000`). A failed search now keeps the unchanged nominal pose with the same geometric criterion as an un-searched candidate. Every candidate records `contact_basis` (`opt6_bilateral_OEM_pad_contact_verified` vs `nominal_CAD_ray_geometric_pad_contact_not_verified`); report them separately.
- **Removed:** the conditional 180-degree "right jaw persists" rule and the depth-capped conditional mode (they only produced possible PASS). The report-only 180-degree diagnostic stays.

Measured on `0000` (env clearance 1.5 mm, decomposition model, 40/100 goal attempts per object): see GraspPlanner_runs/run_K2_fix40, run_L2_fix100, run_N2_*.

## Update 3 (more locations, filtered B stage, minimum occupied voxels) - "N3"

- **Candidate pool:** `axial_samples` 40, `yaw_count` 24, `candidate_height_quantiles` (12 values), `tilt_degrees` [0,+-20], `candidates_per_object` 600, contact search (A) on all of them (`opt6_goal_attempts_per_object` up to 1000).
- **Filtered collision-aware stage (B):** only for starts whose cheap probe shows penetration <= `opt7_goal_collision_skip_depth_m` (2 mm) and clearance deficit <= `opt7_goal_collision_skip_deficit_m` (0.5 mm), at most `opt7_goal_collision_budget_per_object` (40) optimizations per gripper/object (best-ranked candidates first). The probe values and the filter reason are logged in `collision_aware_stage`.
- **Environment rule:** `environment_min_occupied_voxels` (1 = original; 3 in N3): an observed-occupancy collision needs that many DIFFERENT occupied voxels in the inflated link volume. It also applies to the approach/closure sweeps. It is a relaxation, report it as such.
- **Measured (0000, 3 grippers x 4 objects):** N2 (200/object, A+B): 138 PASS, 19 distinct poses, 3.01 CPU-h. N3: 415 PASS, 39 distinct poses (30 with verified pad contact), 1.14 CPU-h. Same pool without B (E3): 399 PASS, 30 poses, 0.92 CPU-h, so the filtered B adds +9 poses for +0.22 CPU-h. Environment-rule sensitivity on the same pool: 1 voxel 23 poses, 3 voxels 30, 5 voxels 33.
- **Reports:** `scripts/opt7_compare_report.py` (comparison HTML) and `scripts/opt7_combined_report.py` (standard report from per-gripper runs).
- Expectation that turned out wrong: the N2-based offline estimate predicted a small gain for a 3-voxel threshold; on the larger pool it was large because the rule also relaxes the approach/closure sweeps.


## Update 4 (pad-face contact rule, 1 mm tolerance, no B stage) - "Q2" (final TDK configuration)

- **Pad-face rectangle** (`target_contact_patch_mode: pad_face_rect`, `target_contact_patch_margin_m: 0.0005`, default `fixed` = old 2.5 mm anchor disc): a pad may touch the target shallowly (depth <= `target_penetration_tolerance_m`) anywhere on its inner OEM face rectangle (+margin on every side). `CADGripper.pad_footprints()` measures the rectangle from the CAD (link frame), `Part.on_pad_face()` tests a world point, `Scene.pad_region()` is used by the gate (`_allowed_pad_contact`), by the swept closure parts (`swept()` keeps the end poses) and by the stage-B penalty.
- **Tolerance** `target_penetration_tolerance_m` = 1 mm (config maximum). It also shifts pads outward in the closure sweep and widens the anchor-to-pad distance of "verified" contact.
- **Stage B off** (`opt7_goal_collision_aware: false`): not needed with the pad-face rule.
- **Measured (0000, 3 grippers x 4 objects, 600 candidates/object, environment min voxels 3):** E3 (disc 2.5 mm, tol 0.5, no B) 399 PASS / 30 distinct poses / 21 verified / 0.92 CPU-h; Q1 (pad face, tol 0.5) 673 / 67 / 59 / 0.94; **Q2 (pad face, tol 1.0) 935 / 176 / 145 / 1.10**. N2 baseline 138 / 19 / 17 / 3.01.
- Final config: `configs/planner_Q2_final.yaml`. Tests: `tests/test_opt7_patch.py`.
- Reports: `scripts/opt7_combined_report.py` (standard report from per-gripper runs), `scripts/opt7_tdk_report.py` (overview).
