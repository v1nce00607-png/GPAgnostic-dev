"""ROS 2 / MoveIt PLAN-ONLY check of exported grasp plans (grasp_planner export-robot). Moves nothing.

For every plan, with the robot's own MoveIt configuration (arm + gripper model, planning scene):
  1. /compute_ik for the pregrasp pose with collision checking (is there a collision-free arm configuration?)
  2. /compute_cartesian_path from the pregrasp along the approach (fraction of the straight line achievable)
  3. the same for the lift and lower (if exported; the tool is NOT attached in the MoveIt scene) and the retreat
Writes <plans_dir>/moveit_check.json and publishes the poses as a PoseArray (topic /grasp_plans) for RViz.
Execution is deliberately NOT implemented: it needs the robot, its gripper driver, human authorization, reduced
speed and an operator at the E-stop (see ROBOT_TEST_CHECKLIST).

STATUS: written without a robot or ROS installation, NOT yet run. Verify the service names and the MoveIt
group/link names of the actual robot first.

Usage (sourced ROS 2 workspace with the robot's MoveIt running, real or fake hardware):
  python3 check_plans.py <plans_dir> --group manipulator --link tool0 --poses flange
  --poses: which exported pose set matches --link: flange (needs --flange-from-mount at export), mount, or tcp
  (only if the URDF contains the gripper and --link is its TCP frame).
  Add the scene cloud (scene_base.ply) to the planning scene (e.g. as an octomap) before trusting collisions.
"""
import argparse, json
from pathlib import Path
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose, PoseArray, PoseStamped
from moveit_msgs.srv import GetCartesianPath, GetPositionIK
from moveit_msgs.msg import RobotState


def pose_msg(p):
    m = Pose(); m.position.x, m.position.y, m.position.z = p['position']
    m.orientation.x, m.orientation.y, m.orientation.z, m.orientation.w = p['orientation_xyzw']; return m


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('plans_dir'); ap.add_argument('--group', default='manipulator')
    ap.add_argument('--link', default='tool0'); ap.add_argument('--poses', choices=['flange', 'mount', 'tcp'], default='flange')
    ap.add_argument('--max-step', type=float, default=.005, help='Cartesian interpolation step [m]')
    a = ap.parse_args(); d = Path(a.plans_dir); data = json.loads((d / 'plans.json').read_text())
    rclpy.init(); node = Node('grasp_plan_check')
    ik = node.create_client(GetPositionIK, '/compute_ik'); cart = node.create_client(GetCartesianPath, '/compute_cartesian_path')
    pub = node.create_publisher(PoseArray, '/grasp_plans', 1)
    for c in (ik, cart):
        if not c.wait_for_service(timeout_sec=10.):
            raise SystemExit(f'service {c.srv_name} not available: is move_group running?')

    def call(cli, req):
        f = cli.call_async(req); rclpy.spin_until_future_complete(node, f, timeout_sec=30.); return f.result()

    out, arr = [], PoseArray(); arr.header.frame_id = data['plans'][0]['frame_id'] if data['plans'] else 'base_link'
    for p in data['plans']:
        seq = {'flange': p.get('flange_poses'), 'mount': p['mount_poses']['approach'], 'tcp': p['tcp_poses']['approach']}[a.poses]
        if not seq:
            raise SystemExit('pose set %r not in the export (flange needs --flange-from-mount)' % a.poses)
        poses = [pose_msg(x) for x in seq]; arr.poses += poses
        q = GetPositionIK.Request(); q.ik_request.group_name = a.group; q.ik_request.ik_link_name = a.link
        q.ik_request.avoid_collisions = True; q.ik_request.pose_stamped = PoseStamped(); q.ik_request.pose_stamped.header.frame_id = p['frame_id']
        q.ik_request.pose_stamped.pose = poses[0]; r = call(ik, q)
        res = dict(plan_id=p['plan_id'], pregrasp_ik=(r.error_code.val == 1) if r else None)
        if res['pregrasp_ik']:
            start = r.solution
            segs = [('approach', poses[1:])]
            lift = next((st for st in p['steps'] if st.get('target') == 'lift'), None)
            if lift:   # lift-and-return: the grasp pose moved by the exported base-frame offset, then back
                up = pose_msg(seq[-1]); up.position.x += lift['offset_base_m'][0]; up.position.y += lift['offset_base_m'][1]; up.position.z += lift['offset_base_m'][2]
                segs += [('lift', [up]), ('lower', [poses[-1]])]
            for name, wps in segs + [('retreat', poses[::-1][1:])]:
                c = GetCartesianPath.Request(); c.header.frame_id = p['frame_id']; c.group_name = a.group; c.link_name = a.link
                c.start_state = start; c.waypoints = wps; c.max_step = a.max_step; c.avoid_collisions = True
                cr = call(cart, c); res[name + '_fraction'] = float(cr.fraction) if cr else None
                if not cr or cr.fraction < 1. or not cr.solution.joint_trajectory.points:
                    break   # retreat starts from the reached grasp configuration only
                jt = cr.solution.joint_trajectory; start = RobotState()
                start.joint_state.name = list(jt.joint_names); start.joint_state.position = list(jt.points[-1].positions)
        out.append(res); node.get_logger().info(str(res))
    pub.publish(arr)
    (d / 'moveit_check.json').write_text(json.dumps(dict(scope='MoveIt plan-only check, nothing executed', group=a.group, link=a.link,
                                                         poses=a.poses, results=out), indent=1))
    node.destroy_node(); rclpy.shutdown()


if __name__ == '__main__':
    main()
