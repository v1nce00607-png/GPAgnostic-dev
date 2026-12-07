# GraspPlanner V3_UR – OPT2 local refinement / CAD witness probe

## Purpose

The OPT1 run on `Hand_tools/0000` completed 2400 grasp evaluations. The observed-scene environment gate passed **16** candidates and the target-body gate passed **229** candidates, but **zero** passed both simultaneously; the number of full geometric PASS cases remains **0**. All 16 environment-PASS cases belong to the `Pliers_001` object and the `OnRobot_RG2` or `OnRobot_RG6` gripper. Every one is rejected by the same conservative target-model gate, at `right_finger_tip_link`.

The 16 passes arise from **two distinct CAD contact pairs** (four gripper-specific contact groups, counting RG2/RG6 separately) with orientation and contact-order variants; they are not 16 independent grasp locations.

## What is new

`scripts/opt2_local_refinement.py` operates **on already saved OPT1 results**. It loads the original scene and gripper CAD from `Hand_tools/0000`, the saved reconstruction and obstacle meshes from the OPT1 results folder, and the 16 environment-PASS grasp records. There is no reprocessing of the 318 RGB-D images.

For each of these candidates it:

1. Audits whether the original open target CAD triangle **surface** intersects individual links. **This is diagnostic data, never a collision clearance PASS** because open/nonmanifold CAD does not certify a closed solid.
2. Applies small gripper-base translations in the gripper's local coordinate frame; the contact pairing and proximity to the original CAD surface must remain within 0.501 mm. It does not alter gripper joint settings, collision margins, target geometry or the observed occupancy map.
3. Re-evaluates `Scene.target_clear` and `Scene.clear` for every variation, then **only** if both static gates pass attempts `Scene.closure` and the continuous `approach` validation.
4. Records all cases in `opt2_local_refinement.json` and writes `OPT2_local_refinement.md`, with original input checksums.

A reported Full PASS must satisfy the original ten gate statuses. No tests or parameters are relaxed to increase the number of passes. **If the original convex hull excludes all local variants, the correct result is still zero**, and the CAD-volume model must be changed with independently justified geometry evidence.

## Install patch

Extract `GraspPlanner_OPT2_LOCAL_PATCH.zip` **into the existing working OPT1 project**. The archive contains only newly named scripts/tests and this README; no existing source module is overwritten. Use the full PowerShell command in the assistant response to install and execute.

## Dependencies

Use the already-working Python `.venv` of the OPT1 project; `python-fcl`, `trimesh`, `numpy`, `scipy`, `PyYAML`, and the original gripper CAD assets must be available.

## Scientific and safety limitations

- New local poses are *candidate refinements*, not physically validated executions.
- A positive result is geometry-only in the observed, annotated scene; robot arm IK, dynamics and unseen surfaces remain unverified.
- An open target triangle surface has no definite interior; collision against its triangles cannot be used alone to declare solid-volume clearance.
- The original OPT1 and baseline results are never edited.
- A geometric PASS count is not an independent success probability and multiple poses share contact pairs.
