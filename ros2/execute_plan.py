"""Execute ONE exported grasp plan (grasp_planner lab-export) on the real robot: MOVES THE ROBOT.

STATUS: written without a robot or ROS installation, NOT yet run. Run it first against fake hardware / URSim.
Safety (operator's responsibility, not enforced by software): human authorization, the pendant speed slider low,
an operator at the E-stop, nobody in the workspace. The script asks for a typed 'yes' before every motion.

Steps (pregrasp -> approach -> close -> open -> retreat; no lift):
  1. gripper opens to the plan's open width                  (onrobot-ros2 /onrobot/sendCommand, width in 1/10 mm)
  2. free move to the planned pregrasp JOINT configuration    (MoveIt /plan_kinematic_path; scene: support plane,
                                                                observed points as cubes, gripper box on tool0)
  3. approach: exactly the exported joint path (checked at export: one IK branch, joint limits, arm meshes vs scene),
     timed by motion.approach_speed_m_s and the contact-zone speed; cut by --stop-at
  4. --stop-at grasp only: close ('c' = close with the driver's force), wait, open to the plan's open width
  5. retreat: the same joint path reversed
--stop-at pregrasp: steps 1-2 only. hover: approach up to motion.hover_m before the grasp pose, then retreat.

Usage (sourced ROS 2 workspace; ur_robot_driver + ur_moveit_config + onrobot-ros2 running):
  python3 execute_plan.py <lab_export_dir> --plan <plan_id> --stop-at pregrasp|hover|grasp --authorized-by "<name>"
"""
import argparse, json, time
from pathlib import Path
import numpy as np, yaml
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Pose
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import (AttachedCollisionObject, CollisionObject, Constraints, JointConstraint, MotionPlanRequest,
                             PlanningScene, RobotTrajectory)
from moveit_msgs.srv import ApplyPlanningScene, GetMotionPlan
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
import plan_steps as ps   # ROS-free part (tested without ROS)


def confirm(text):
    if input(f'\n>>> {text}\n    type yes to continue, anything else aborts: ').strip().lower() != 'yes':
        raise SystemExit('aborted by the operator (nothing further sent)')


def dur(t):
    return Duration(sec=int(t), nanosec=int((t - int(t)) * 1e9))


def box(id_, frame, size, center, quat=(0., 0., 0., 1.)):
    o = CollisionObject(); o.id = id_; o.header.frame_id = frame; o.operation = CollisionObject.ADD
    s = SolidPrimitive(); s.type = SolidPrimitive.BOX; s.dimensions = [float(x) for x in size]
    p = Pose(); p.position.x, p.position.y, p.position.z = (float(x) for x in center)
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = quat
    o.primitives.append(s); o.primitive_poses.append(p); return o


def timed(a):
    """JointTrajectory through the samples of plan_steps.approach()/retreat()."""
    jt = JointTrajectory(); jt.joint_names = list(a['names'])
    jt.points = [JointTrajectoryPoint(positions=[float(x) for x in q], time_from_start=dur(float(t))) for q, t in zip(a['Q'], a['t'])]
    return jt


class Runner(Node):
    def __init__(self, lab):
        super().__init__('grasp_plan_executor'); self.lab = lab; self.js = None
        self.create_subscription(JointState, '/joint_states', lambda m: setattr(self, 'js', m), 10)
        self.plan_srv = self.create_client(GetMotionPlan, '/plan_kinematic_path')
        self.scene_srv = self.create_client(ApplyPlanningScene, '/apply_planning_scene')
        self.exec_ac = ActionClient(self, ExecuteTrajectory, '/execute_trajectory')
        from onrobot_rg_msgs.srv import SetCommand
        self.SetCommand = SetCommand; self.grip_srv = self.create_client(SetCommand, lab['gripper']['command_service'])
        for c in (self.plan_srv, self.scene_srv, self.grip_srv):
            if not c.wait_for_service(timeout_sec=10.):
                raise SystemExit(f'service {c.srv_name} not available (move_group / onrobot driver running?)')
        if not self.exec_ac.wait_for_server(timeout_sec=10.):
            raise SystemExit('action /execute_trajectory not available (move_group running?)')

    def call(self, cli, req, timeout=30.):
        f = cli.call_async(req); rclpy.spin_until_future_complete(self, f, timeout_sec=timeout)
        if f.result() is None:
            raise SystemExit(f'{cli.srv_name}: no response')
        return f.result()

    def joints(self, names):
        t0 = time.time()
        while self.js is None and time.time() - t0 < 5.:
            rclpy.spin_once(self, timeout_sec=.1)
        if self.js is None:
            raise SystemExit('no /joint_states received')
        m = dict(zip(self.js.name, self.js.position)); return np.array([m[n] for n in names])

    def gripper(self, command):
        self.get_logger().info(f'gripper command {command}')
        r = self.call(self.grip_srv, self.SetCommand.Request(command=str(command)))
        if not r.success:
            raise SystemExit(f'gripper command failed: {r.message}')
        time.sleep(float(self.lab['gripper']['settle_s']))

    def execute(self, jt):
        g = ExecuteTrajectory.Goal(); g.trajectory = RobotTrajectory(joint_trajectory=jt)
        f = self.exec_ac.send_goal_async(g); rclpy.spin_until_future_complete(self, f)
        h = f.result()
        if not h.accepted:
            raise SystemExit('trajectory rejected')
        try:
            r = h.get_result_async(); rclpy.spin_until_future_complete(self, r)
        except KeyboardInterrupt:
            h.cancel_goal_async(); raise SystemExit('cancelled by Ctrl+C (use the E-stop if the arm keeps moving)')
        if r.result().result.error_code.val != 1:
            raise SystemExit(f'execution failed: MoveIt error {r.result().result.error_code.val}')

    def scene(self, sc):
        ps = PlanningScene(); ps.is_diff = True; f = sc['frame_id']
        n, d = np.asarray(sc['support_plane']['normal']), sc['support_plane']['d']   # thin 3 m slab just below the plane
        n = n / np.linalg.norm(n); c = -(d + .01) * n; ax = np.cross([0, 0, 1.], n); s = np.linalg.norm(ax); ang = np.arctan2(s, n[2])
        q = (0., 0., 0., 1.) if s < 1e-9 else tuple(float(x) for x in np.r_[ax / s * np.sin(ang / 2), np.cos(ang / 2)])   # box z -> plane normal
        ps.world.collision_objects.append(box('support_plane', f, [3., 3., .02], c, q))
        cubes = CollisionObject(); cubes.id = 'observed_scene'; cubes.header.frame_id = f; cubes.operation = CollisionObject.ADD
        for p in sc['cubes']:
            s_ = SolidPrimitive(); s_.type = SolidPrimitive.BOX; s_.dimensions = [sc['cube_size_m']] * 3; pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = (float(x) for x in p); pose.orientation.w = 1.
            cubes.primitives.append(s_); cubes.primitive_poses.append(pose)
        ps.world.collision_objects.append(cubes)
        gb = sc['gripper_box']; a = AttachedCollisionObject(); a.link_name = gb['link']
        a.object = box('gripper', gb['link'], gb['size'], gb['center']); a.touch_links = [gb['link']]
        ps.robot_state.attached_collision_objects.append(a); ps.robot_state.is_diff = True
        if not self.call(self.scene_srv, ApplyPlanningScene.Request(scene=ps)).success:
            raise SystemExit('planning scene not applied')

    def free_move(self, group, names, q):
        r = MotionPlanRequest(); r.group_name = group; r.start_state.is_diff = True
        r.goal_constraints = [Constraints(joint_constraints=[JointConstraint(joint_name=n, position=float(v), tolerance_above=1e-3,
                                                                             tolerance_below=1e-3, weight=1.) for n, v in zip(names, q)])]
        r.max_velocity_scaling_factor = float(self.lab['motion']['free_velocity_scaling'])
        r.max_acceleration_scaling_factor = float(self.lab['motion']['free_acceleration_scaling'])
        r.allowed_planning_time = 10.; r.num_planning_attempts = 5
        res = self.call(self.plan_srv, GetMotionPlan.Request(motion_plan_request=r)).motion_plan_response
        if res.error_code.val != 1:
            raise SystemExit(f'MoveIt found no collision-free free move to the pregrasp (error {res.error_code.val})')
        return res.trajectory.joint_trajectory


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('plans_dir'); ap.add_argument('--plan', required=True)
    ap.add_argument('--stop-at', choices=['pregrasp', 'hover', 'grasp'], default='pregrasp')
    ap.add_argument('--authorized-by', required=True, help='name of the person who authorized this execution')
    a = ap.parse_args(); d = Path(a.plans_dir)
    lab = yaml.safe_load((d / 'lab.yaml').read_text()); sc = json.loads((d / 'moveit_scene.json').read_text())
    plan = next((p for p in json.loads((d / 'plans.json').read_text())['plans'] if p['plan_id'] == a.plan), None)
    if plan is None:
        raise SystemExit(f'plan {a.plan} not in {d / "plans.json"}')
    ap_ = ps.approach(plan, lab, a.stop_at); names, Q0, m = ap_['names'], ap_['Q'][0], lab['motion']; w = ps.gripper_widths(plan)
    open_w, L = w['open_m'], float(ap_['dist'][-1])
    print(json.dumps(dict(plan=a.plan, object_label_evaluation_only=plan.get('object_label_evaluation_only'), stop_at=a.stop_at,
                          authorized_by=a.authorized_by, approach_samples=len(ap_['Q']), approach_length_m=L, approach_duration_s=float(ap_['t'][-1]),
                          gripper=w, status=plan['status']), indent=1))
    confirm(f'authorized by {a.authorized_by}; pendant speed slider low; operator at the E-stop; workspace clear?')
    rclpy.init(); node = Runner(lab)
    try:
        node.scene(sc)
        confirm(f'open the gripper to {open_w * 1e3:.1f} mm?'); node.gripper(ps.width_command(open_w))
        confirm('free move (MoveIt) to the pregrasp?'); node.execute(node.free_move(lab['robot']['moveit_group'], names, Q0))
        if a.stop_at == 'pregrasp':
            print('stopped at the pregrasp: check by eye that the jaws straddle the object; move away with the pendant'); return
        err = np.degrees(np.abs(node.joints(names) - Q0).max())
        if err > m['start_tolerance_deg']:
            raise SystemExit(f'arm is {err:.2f} deg away from the planned pregrasp (> {m["start_tolerance_deg"]}): not starting the approach')
        confirm(f'approach {L * 1e3:.0f} mm along the checked path ({a.stop_at})?')
        node.execute(timed(ap_))
        if a.stop_at == 'grasp':
            confirm('close the gripper?'); node.gripper('c')
            confirm(f'open the gripper to {open_w * 1e3:.1f} mm?'); node.gripper(ps.width_command(open_w))
        confirm('retreat along the same path?')
        node.execute(timed(ps.retreat(ap_)))
        print('done: fill trial_log.csv (result, failure reason, video file)')
    finally:
        node.destroy_node(); rclpy.shutdown()


if __name__ == '__main__':
    main()
