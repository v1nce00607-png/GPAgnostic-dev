# OPT6 — 3-axis OEM fingertip/CAD contact-goal optimizer

## Research goal

Recover **same-pose** `target_body PASS + environment PASS` at an actual bilateral OEM/CAD **contact-goal pose**; preserve the previously observed 15 collision-clear open staging poses *as a separate metric*. No synthetic success, arbitrary collision-tolerance increase, or RGB-D point deletion is introduced. This is not lifting, robot-arm planning, dynamics, or force closure.

## Evidence and why this patch was necessary

Uploaded 80-candidate JOINTPAIR run for OnRobot 2FG7 / Pliers_002: 72 environment passes, 15 target-body + environment passes **only at relocated open staging**, zero goal-contact static passes, zero bilateral contact. The 12 one-dimensional adaptive attempts either failed to obtain two-sided pad contact or rejected a wide local CAD OBB. OEM fingertip geometry can be millimetres off an exact contact ray in **three** independent directions, which a one-dimensional width search cannot fix.

## New computation

1. Keep the **two fixed original CAD triangle contact anchors** and OEM URDF FK. Validate both anchors belong to original target CAD triangles.
2. Optimize a four-variable configuration: original OEM mount **X,Y,Z translation** in grasp coordinates (bounded to ±8 mm), plus OEM jaw aperture within the actual gripper's joint range (no invented opening).
3. At each least-squares evaluation, transform the anchors into each *OEM fingertip collision mesh's* coordinate frame. Compute closest triangles restricted to **inward-facing** fingerpad faces, separately per side (no right-pad contact satisfying left side).
4. Collect promising configurations, verify BOTH target-body and environment collisions plus OEM self-collision at the same **final contact-goal** pose using existing Scene gates. Reject any actual CAD intersection outside permitted localized contacts.
5. Record the opening state and run the existing entire `approach` / `closure` validators. Report those gates independently. A static goal-contact PASS must **never** be equated with an executable grasp or physical holding force.
6. If optimization fails, preserve the separate JOINTPAIR open staging fallback. It remains `pose_phase=open_pregrasp_staging_no_contact` and contact geometry FAIL.

## Configurable bounded budget (enabled ONLY in this experiment)

- `opt6_goal_optimizer_enabled: true`
- `opt6_goal_attempts_per_object: 12` (80 total candidates, first 12 receive contact goal search)
- `opt6_goal_translation_limit_m: 0.008`
- `opt6_goal_extra_close_m: 0.012`
- `opt6_goal_multistart: 3`
- `opt6_goal_max_nfev_per_seed: 35`
- `opt6_goal_max_distance_evaluations: 650`
- `adaptive_attempts_per_object: 0` (avoid the previous slow one-dimensional solver for the focused comparison; keep its feature in source unchanged)

No scene sensor, CAD, target/contact/environment collision tolerances, or OEM hard limits are loosened.

## Verification and interpretation

The included tests use synthetic true triangle meshes plus mock collision functions because **actual OEM meshes and 318 RGB-D frame dataset are not bundled**. The Windows runner copies the *existing installed JOINTPAIR project* with its OEM meshes, runs regression tests, and then performs an isolated 80-candidate 2FG7/Pliers_002 dataset evaluation against the OPT4 raw fusion cache.

Read `OPT6_CONTACT_GOAL_metrics.md` first. The critical metric is `joint_static_contact_goal_with_dual_contact` (same-pose target + environment + both actual inward OEM tip contacts). `joint_static_open_pregrasp` is NOT a grasp. Additional `validated_approach`, `validated_closure`, and `full_model_PASS` must be obtained independently. Scientific certainty is limited by `original_surface_ablation` (open CAD does not certify unseen interior solidity) and the prior `experimental_roi` halo deletion (not independently certified empty space).
