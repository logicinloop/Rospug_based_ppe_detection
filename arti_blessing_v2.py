#!/usr/bin/env python
# encoding: utf-8
"""
arti_blessing_v2.py  -  rospug (Hiwonder Pug, ROS Melodic)

Takes-blessing-from-arti motion:
  stand -> shift weight onto hind legs -> raise both front limbs
        -> bow (body dips forward, paws stay up) -> rise -> lower -> stand

How it works
  * Each pose is defined as FOOT POSITIONS (x, y, z, metres, relative to each
    leg's hip joint - same convention as the Hiwonder tutorial demo01).
  * The robot's own IK service (/ros_robot_controller/robot/set_leg_ik)
    converts them to the 12 joint angles. If a pose is unreachable the IK
    says so and the script aborts BEFORE moving anything.
  * Angles are sent to /ros_robot_controller/robot/set_joint_angle in small
    eased steps.

Leg order everywhere:  FR, FL, BR, BL
Foot axes (tutorial):  x forward, y sideways, z up (negative = below hip)

Run:
  rosrun line_follower arti_blessing_v2.py _dry_run:=true   # IK only, no motion
  rosrun line_follower arti_blessing_v2.py _speed:=0.5      # half speed
  rosrun line_follower arti_blessing_v2.py _stand_z:=-0.12  # if stand height looks off

THE POSE NUMBERS BELOW ARE FIRST GUESSES - tune with the robot held / on a stand.
"""
import rospy
from std_srvs.srv import Empty
from ros_robot_controller.msg import SetJointAngle
from ros_robot_controller.srv import SetLegIK

LEG_ORDER = ['FR', 'FL', 'BR', 'BL']
RATE_HZ = 20


def ease(t):
    """Smooth 0..1 -> 0..1 (smoothstep)."""
    return t * t * (3.0 - 2.0 * t)


def build_poses(stand_z, paw_z, bow_depth, bow_front_z):
    """Each pose: dict leg -> (x, y, z) foot position in metres."""
    def all_legs(x, y, z):
        return dict((l, (x, y, z)) for l in LEG_ORDER)

    stand = all_legs(-0.01, 0.0, stand_z)

    # Weight onto hind legs: hind feet come forward under the body and bend
    # (lower the centre of mass); front feet unload slightly.
    weight_back = dict(stand)
    weight_back['BR'] = (0.03, 0.0, stand_z + 0.02)
    weight_back['BL'] = (0.03, 0.0, stand_z + 0.02)
    weight_back['FR'] = (0.00, 0.0, stand_z)
    weight_back['FL'] = (0.00, 0.0, stand_z)

    # Front paws up and forward, like hands held over the diya.
    raised = dict(weight_back)
    raised['FR'] = (0.07, 0.0, paw_z)
    raised['FL'] = (0.07, 0.0, paw_z)

    # Bow (play-bow): BACK UP, FRONT LIMBS LOW near the ground.
    # Hind legs extend tall; front legs fold forward and down.
    #   bow_depth   = how far the hind legs extend beyond the crouch (bigger = back higher)
    #   bow_front_z = front foot height relative to its hip (closer to 0 = front lower)
    bow = dict(raised)
    bow['BR'] = (0.00, 0.0, stand_z + 0.02 - bow_depth)
    bow['BL'] = (0.00, 0.0, stand_z + 0.02 - bow_depth)
    bow['FR'] = (0.05, 0.0, bow_front_z)
    bow['FL'] = (0.05, 0.0, bow_front_z)

    return stand, weight_back, raised, bow


class Blessing(object):

    def __init__(self):
        self.dry = rospy.get_param('~dry_run', False)
        self.speed = float(rospy.get_param('~speed', 1.0))
        stand_z = float(rospy.get_param('~stand_z', -0.10))
        paw_z = float(rospy.get_param('~paw_z', -0.03))        # higher (towards 0) = paws raised more
        bow_depth = float(rospy.get_param('~bow_depth', 0.07))  # bigger = back goes higher
        bow_front_z = float(rospy.get_param('~bow_front_z', -0.06))  # closer to 0 = front lower

        self.pub = rospy.Publisher('/ros_robot_controller/robot/set_joint_angle',
                                   SetJointAngle, queue_size=1)
        rospy.loginfo('Waiting for IK service ...')
        rospy.wait_for_service('/ros_robot_controller/robot/set_leg_ik', timeout=5.0)
        self.ik = rospy.ServiceProxy('/ros_robot_controller/robot/set_leg_ik', SetLegIK)

        stand, weight_back, raised, bow = build_poses(stand_z, paw_z, bow_depth, bow_front_z)
        # (name, pose, move seconds, hold seconds)
        self.steps = [
            ('weight to hind legs', weight_back, 1.5, 0.5),
            ('raise front limbs',   raised,      2.0, 0.8),
            ('bow head',            bow,         1.5, 1.5),
            ('rise from bow',       raised,      1.5, 0.8),
            ('lower front limbs',   weight_back, 2.0, 0.5),
            ('back to stand',       stand,       1.5, 0.0),
        ]
        self.stand_pose = stand

        # Solve ALL poses up front. Abort if any is unreachable.
        self.angles = {}
        for name, pose in [('stand', stand)] + [(s[0], s[1]) for s in self.steps]:
            self.angles[name] = self._solve(name, pose)

    def _solve(self, name, pose):
        xs = [pose[l][0] for l in LEG_ORDER]
        ys = [pose[l][1] for l in LEG_ORDER]
        zs = [pose[l][2] for l in LEG_ORDER]
        res = self.ik(xs + ys + zs)         # same flattening as the tutorial (3x4 -> 12)
        if not res.success:
            raise RuntimeError("IK failed for pose '%s' - target out of reach. "
                               "Reduce the foot offsets for that pose." % name)
        ang = list(res.joint_angle)
        rospy.loginfo("IK '%s': %s", name, ['%.2f' % a for a in ang])
        return ang

    def _send(self, ang, duration):
        msg = SetJointAngle()
        msg.joint_angle = ang
        msg.duration = duration
        self.pub.publish(msg)

    def _go_home(self):
        try:
            rospy.wait_for_service('/pug_control/go_home', timeout=2.0)
            rospy.ServiceProxy('/pug_control/go_home', Empty)()
            rospy.sleep(2.5)
        except Exception as e:
            rospy.logwarn('go_home not available (%s) - continuing', e)

    def _move(self, start, target, duration):
        duration = duration / self.speed
        n = max(1, int(duration * RATE_HZ))
        rate = rospy.Rate(RATE_HZ)
        for i in range(1, n + 1):
            if rospy.is_shutdown():
                return
            a = ease(i / float(n))
            ang = [s + (t - s) * a for s, t in zip(start, target)]
            self._send(ang, 2.0 / RATE_HZ)
            rate.sleep()

    def run(self):
        if self.dry:
            rospy.loginfo('DRY RUN: IK solved for every pose above, nothing sent.')
            return
        rospy.sleep(0.5)
        self._go_home()
        # settle onto the IK stand pose first
        cur = self.angles['stand']
        self._send(cur, 1.5)
        rospy.sleep(2.0)

        for name, _pose, move_t, hold_t in self.steps:
            rospy.loginfo('-> %s', name)
            tgt = self.angles[name]
            self._move(cur, tgt, move_t)
            cur = tgt
            rospy.sleep(hold_t / self.speed)
        rospy.loginfo('Done.')

    def safe_stop(self):
        try:
            self._send(self.angles['stand'], 1.5)
        except Exception:
            pass


if __name__ == '__main__':
    rospy.init_node('arti_blessing')
    node = None
    try:
        node = Blessing()
        rospy.on_shutdown(lambda: node.safe_stop() if node and not node.dry else None)
        node.run()
    except rospy.ROSInterruptException:
        pass
    except RuntimeError as e:
        rospy.logerr(str(e))
