# OPT5 JOINTPAIR — target-body + environment joint-static repair

**Scope:** targeted 2FG7 / Pliers_002 test first, using the exact same 318-frame RGB-D data and OPT4 raw fusion cache. Do not compare the new 80-candidate run with 2400-candidate OPT4 as if the budgets matched.

## Changes

1. `grasp_planner/adaptive_contact.py`: when CAD anchors are known, compute a small **contact-local OBB**, not a full 24 mm cross-section that includes unrelated plier geometry. Both the full-band width (diagnostic) and active contact-local width are recorded. Never silently claim an oversized OBB fits the OEM maximum aperture. If the full requested clearance is impossible, cap the *preference* at OEM aperture, but only if at least 0.2 mm clearance per side remains in the local OBB. This **does not** waive collision checks.
2. `grasp_planner/geometry_planner.py`: fix OPT5 pre-screening to use **the same pad-translation policy** as final `target_body` validation (previously the open surface ablation pre-screen shifted pads by 0.5 mm when final verification did not). After CAD contact candidate rejection, optionally search limited original OEM **open pregrasp** configurations; every target-body and environmental clearance is recalculated at the exact new pose. Store `pose_phase` on every candidate. Recompute actual `world_from_tcp` and use the actual opening TCP for approach.
3. `grasp_planner/static_pair.py`: bounded local jaw-aperture and retreat/lateral search using actual `Scene.target_clear`, `Scene.clear` and original OEM FK/self-collision. **No target/contact/collision tolerance is increased** and **no RGB-D occupancy is deleted**.
4. `grasp_planner/geometry_config.py`: staging is OFF by default, enabled only by explicit config flags. It never upgrades `contact_geometry` or `closure` to PASS.
5. `scripts/opt5_adaptive_metrics.py`: split `joint_static_contact_goal` from `joint_static_open_pregrasp`; reported `joint_static` total across phases is **not directly comparable** with earlier contact-goal-only measurement.

## Critical scientific interpretation

`target_body PASS` and `environment PASS` in `open_pregrasp_staging_no_contact` prove static collision clearance **at the OPEN, relocated OEM gripper pose** in the inherited experimental scene. They **do not** mean the CAD object has been grasped. For a successful grasp, the separate `contact_goal` pose must pass both gates **AND** bilateral OEM CAD contact; only then approach/closure can be validated.

If the goal-contact joint PASS remains 0 while the staging pair is greater than 0, the next task is the trajectory/contact optimization **between** the two states, not weakening collision margins or calling an open pose a success.

`original_surface_ablation` of nonwatertight CAD and `experimental_roi` scene filtering are conditional ablations, not physical solid or free-space certificates. The original open CAD triangle intersections of non-pad links continue to block.

## Verification

Targeted tests: `tests/test_opt5_jointpair.py`, `tests/test_opt5_adaptive.py`, `tests/test_opt5_adaptive_performance.py`, `tests/test_opt5.py`, `tests/test_opt4_halo.py`, `tests/test_opt3.py`, `tests/test_optimization.py`, `tests/test_opt2_local_refinement.py`, `tests/test_opt5_cad_audit_hotfix.py`.

Run regression tests **before** the dataset run. Manufacturer mesh asset/URDF files must remain under the user's installed project; this patch intentionally contains no OEM CAD assets.
