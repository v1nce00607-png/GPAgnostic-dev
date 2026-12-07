# GPagnostic OPT5 — CAD-Guided Adaptive Closure & Open-CAD Target Surface Ablation

This is an **experimental OPT5 patch**, not a physical grasp certificate or a replacement for the conservative target-body benchmark.

## Method

1. The pose's X jaw axis defines a local oriented reference box. Use original CAD vertices near the proposed contact center (configurable cross-section) to estimate the *opening required to approach the grasp*. The OBB is **not** a collision solid or a closure target.
2. For each candidate searched, start at the maximum of OEM extra opening and box width + bilateral safety margin. The entire gripper's original URDF kinematics are used to evaluate each aperture.
3. Compare **each** original OEM fingertip mesh to **its corresponding** CAD contact anchor (right/right, left/left). Search from open to closed. Refine the closest coarse sample with scalar minimization of the worst fingertip gap. No fixed arbitrary stroke is applied.
4. Once both pad distances are within tolerance, independently validate static OEM self-collision, original target mesh collision, and environmental collision. Continue only if all are PASS. A bounded jaw-axis mount adjustment is allowed and recorded; the mount remains fixed during closure.
5. Validate approach and segmented closure with the existing original `Scene.translation` and `Scene.closure` collision gates. An unsuccessful or budget-excluded adaptive candidate **cannot** acquire a fabricated Full PASS.

## Target-body model switch

`target_body_model: conservative_hull` retains the pre-existing convex-envelope test. This is the baseline for comparison.

`target_body_model: original_surface_ablation` uses original CAD *triangle surface* intersection as the narrow phase when the target CAD is non-watertight. It **fails for any nonpad intersection with the original triangles**. Fingertip intersections must be shallow, at the expected surface anchors, and within the pad patch. Where the convex envelope intersects but the original open triangles do not, the candidate receives an explicitly **conditional** surface-model PASS.

**Critical limitation:** no triangle intersection does not establish that a gripper link is outside a **solid** object when the mesh has holes / missing faces. The interior remains `UNVERIFIED_NONWATERTIGHT`. These conditional results must not be presented as certified physical grasps. The existing OPT4 ROI background-point deletion is a second independent experimental assumption. A future watertight mesh / independently measured free-space certificate is required for robust validation.

## Key configuration

- `target_body_model`: `original_surface_ablation` (set `conservative_hull` for baseline).
- `adaptive_closure_enabled`: `true`.
- `adaptive_obb_half_window_m`: `0.012`.
- `adaptive_obb_side_clearance_m`: `0.003`.
- `adaptive_contact_tolerance_m`: `0.0004` (0.4 mm CAD-model tolerance; **NOT** 0.01 mm real-world accuracy).
- `adaptive_contact_search_steps`: `17`.
- `adaptive_contact_undertravel_m`: `0.001`.
- `adaptive_attempts_per_object`: `48` to limit the CAD nearest-triangle searches. Remaining candidates retain static diagnostics but **cannot** claim an adaptive CAD-contact PASS.
- `adaptive_mount_x_offsets_m`: `[0.0, -0.001, 0.001, -0.002, 0.002]`.
- `opt5_closure_step_m`: `0.0005` for 2FG7; `closure_step_rad: 0.015` for RG models.

## Expected artifacts

- `all_candidates.json` stores all 10 original gate statuses, `adaptive_CAD_closure`, `target_collision_model`, `certified_solid_target_collision`, and scope labels.
- `OPT5_ADAPTIVE_metrics.md` compares the OPT4 benchmark with this experimental model, separates two-sided OEM contact, common static, approach, closure, conditional Full and **certified solid** Full PASS.
- `OPT5_2FG7_CAD_audit.json` / `OPT5_2FG7_visual_collision.html` inherited from the existing OPT5 CAD audit.

## What this does not do

- Does not change OEM STL/URDF geometry or override a positive `original_target_CAD_triangle_intersection` for nonpad links.
- Does not delete extra RGB-D points, assume the red approach line is collision-free, bypass table/other CAD/environment checks, or change all 10 gates.
- Does not prove force closure, friction, dynamics, robot-arm IK, or unseen volume clearance.
- Cannot verify the user's proprietary OEM meshes or 318 RGB-D captures without a complete Windows dataset; runtime integration must occur on the user's machine.
