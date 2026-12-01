#!/usr/bin/env python3
"""
brown_box_approach.py - RosPug: find a brown cardboard box (camera), walk to it,
avoid obstacles on the way (lidar), STOP BASED ON LIDAR ONLY, wait 2 min,
turn away, search for the next box, repeat.

  Camera -> finds brown blob, steers toward it (never decides to stop)
  Lidar  -> (1) stops the robot at <= stop_lidar from the box
            (2) detects OTHER objects in the walking corridor -> AVOID state
  /cmd_vel -> walking

States:
  SEARCH -> APPROACH -> WAIT -> TURN_AWAY -> SEARCH ...
                |
                +-> AVOID (obstacle in the way: turn to the free side,
                           walk past it) -> SEARCH (rotate, find box again)

How an obstacle is told apart from the box:
  The box range is tracked (camera bearing -> lidar range at that bearing,
  dead-reckoned while walking). Anything in the corridor ahead that is CLOSER
  than the box by more than `box_margin` is an obstacle. Once the box is
  "latched" very close (closest < latch_dist) avoidance is switched off, so
  the box itself is never avoided.

CALIBRATE the stop distance first (robot does not move):
    python3 ~/brown_box_approach.py _calibrate:=true
DRY RUN (logs only, no motion):  python3 ~/brown_box_approach.py _dry_run:=true
REAL RUN:                        python3 ~/brown_box_approach.py
Disable avoidance:               _avoid_enable:=false
Debug image: http://<robot-ip>:8080/stream?topic=/brown_box/debug_image
Ctrl+C always publishes a zero Twist (stop).
"""
import math
import time
from collections import deque

import cv2
import numpy as np
import rospy
from geometry_msgs.msg import Twist
from sensor_msgs.msg import CompressedImage, Image, Imu, LaserScan
from std_srvs.srv import Empty


class Turn:
    """Measures how far the robot has rotated (gyro; falls back to commanded rate)."""

    def __init__(self, node):
        self.n = node
        self.y0 = node.yaw_int
        self.t_last = time.time()
        self.est = 0.0

    def update(self, cmd_ang):
        now = time.time()
        self.est += abs(cmd_ang) * (now - self.t_last)
        self.t_last = now
        if self.n.imu_fresh():
            return abs(self.n.yaw_int - self.y0)
        return self.est


class BoxApproach:
    def __init__(self):
        P = rospy.get_param
        self.dry_run = P("~dry_run", False)
        self.calibrate_mode = P("~calibrate", False)

        # ---- LIDAR stop logic (lidar readings, metres) ----
        self.stop_lidar = P("~stop_lidar", 0.22)
        self.hard_stop = P("~hard_stop", 0.15)       # immediate stop, no confirmation
        self.latch_dist = P("~latch_dist", 0.30)     # box seen inside this is "remembered"
        self.vanish_s = P("~vanish_s", 2.0)          # remembered box gone this long = arrived
        self.hit_window = P("~hit_window_s", 1.5)    # window for flicker-tolerant stop
        self.hit_count = int(P("~hit_count", 2))     # readings <= stop_lidar inside window
        self.slow_dist = P("~slow_dist", 0.40)       # walk slower inside this
        self.commit_dist = P("~commit_dist", 0.8)    # camera lost inside this: keep walking
        self.max_range = P("~max_range", 2.0)        # ignore brown things farther than this
        self.front_half = math.radians(P("~front_half_deg", 25.0))
        self.nearest_k = int(P("~nearest_k", 3))     # k-th smallest range = nearest
        self.blind_walk_s = P("~blind_walk_s", 25.0)

        # ---- OBSTACLE AVOIDANCE (lidar) ----
        self.avoid_enable = P("~avoid_enable", True)
        self.avoid_dist = P("~avoid_dist", 0.35)        # obstacle inside this (forward, m) triggers avoid
        self.corridor_half = P("~corridor_half", 0.13)  # half width of the walking corridor (m) ~ robot half width + margin
        self.box_margin = P("~box_margin", 0.10)        # object must be this much closer than the box to be an obstacle
        self.obs_pts = int(P("~obs_pts", 2))            # min lidar points to count as obstacle
        self.obs_cycles = int(P("~obs_cycles", 3))      # consecutive 0.1 s cycles before reacting
        self.avoid_ang = P("~avoid_ang", 0.4)           # rad/s turn rate while avoiding
        self.avoid_speed = P("~avoid_speed", 0.04)      # m/s while walking past the obstacle
        self.avoid_side_deg = P("~avoid_side_deg", 55.0)  # centre of left/right free-space sectors
        self.avoid_max_turn = P("~avoid_max_turn_deg", 150.0)
        self.clear_dist = P("~clear_dist", 0.45)        # path must be free this far ahead to start bypass
        self.bypass_min_s = P("~bypass_min_s", 2.0)
        self.bypass_s = P("~bypass_s", 10.0)            # max time walking past the obstacle
        self.side_clear = P("~side_clear", 0.25)        # obstacle side must be clear by this (m)
        self.avoid_tries = int(P("~avoid_tries", 3))

        # ---- motion ----
        self.fwd_speed = P("~fwd_speed", 0.03)
        self.slow_speed = P("~slow_speed", 0.02)
        self.search_ang = P("~search_ang", 0.4)       # rad/s, + = counter-clockwise
        self.k_turn = P("~k_turn", 0.8)
        self.max_ang = P("~max_ang", 0.4)
        self.deadband = math.radians(P("~deadband_deg", 4.0))
        self.turn_in_place = math.radians(P("~turn_in_place_deg", 15.0))

        # ---- timing ----
        self.wait_s = P("~wait_s", 120.0)
        self.turn_away_deg = P("~turn_away_deg", 120.0)
        self.lost_timeout = P("~lost_timeout", 1.5)
        self.approach_timeout = P("~approach_timeout", 180.0)

        # ---- geometry ----
        self.front = math.radians(P("~front_angle_deg", 0.0))   # straight ahead in lidar frame (+ = left/CCW)
        self.half = math.radians(P("~sector_half_deg", 8.0))
        self.hfov = math.radians(P("~hfov_deg", 62.0))

        # ---- vision (OpenCV HSV: H 0-179) ----
        self.hsv_lo = np.array(P("~hsv_lo", [5, 60, 50]), np.uint8)
        self.hsv_hi = np.array(P("~hsv_hi", [25, 200, 220]), np.uint8)
        self.min_area = P("~min_area", 600)
        self.ignore_bottom = P("~ignore_bottom_frac", 0.0)

        # ---- state ----
        self.scan = None
        self.blob = None            # (bearing_rad [+right], area, time)
        self.last_img_t = None
        self.yaw_int = 0.0
        self.imu_t = None
        self._dbg_t = 0.0
        self.box_range0 = None      # box range when it was found (for obstacle logic)

        self.pub = rospy.Publisher("/cmd_vel", Twist, queue_size=1)
        self.dbg_pub = rospy.Publisher("/brown_box/debug_image", Image, queue_size=1)
        rospy.Subscriber("/scan", LaserScan, self.on_scan, queue_size=1)
        if not self.calibrate_mode:
            rospy.Subscriber(P("~image_topic", "/csi_camera/image_color/compressed"),
                             CompressedImage, self.on_image, queue_size=1, buff_size=2 ** 22)
            rospy.Subscriber("/imu", Imu, self.on_imu, queue_size=5)

    # ------------------------------------------------------------ callbacks
    def on_scan(self, msg):
        self.scan = msg

    def on_imu(self, msg):
        now = time.time()
        if self.imu_t is not None and now - self.imu_t < 0.5:
            self.yaw_int += msg.angular_velocity.z * (now - self.imu_t)
        self.imu_t = now

    def imu_fresh(self):
        return self.imu_t is not None and time.time() - self.imu_t < 0.5

    def on_image(self, msg):
        img = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return
        img = cv2.resize(img, (320, 240))
        h, w = img.shape[:2]
        self.last_img_t = time.time()

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.hsv_lo, self.hsv_hi)
        if self.ignore_bottom > 0:
            mask[int(h * (1.0 - self.ignore_bottom)):, :] = 0
        k = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
        cnts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]

        best, best_area = None, 0.0
        for c in cnts:
            a = cv2.contourArea(c)
            if a > best_area:
                best, best_area = c, a

        found = best is not None and best_area >= self.min_area
        if found:
            M = cv2.moments(best)
            cx = M["m10"] / M["m00"] if M["m00"] > 0 else w / 2.0
            bearing = (cx - w / 2.0) / (w / 2.0) * (self.hfov / 2.0)  # + = right
            self.blob = (bearing, best_area, time.time())
        else:
            self.blob = None

        if time.time() - self._dbg_t > 0.2 and self.dbg_pub.get_num_connections() > 0:
            self._dbg_t = time.time()
            over = img.copy()
            over[mask > 0] = (0, 255, 0)
            dbg = cv2.addWeighted(over, 0.4, img, 0.6, 0)
            if found:
                x, y, bw, bh = cv2.boundingRect(best)
                cv2.rectangle(dbg, (x, y), (x + bw, y + bh), (0, 0, 255), 2)
                cv2.putText(dbg, "%.0fdeg a=%d" % (math.degrees(bearing), best_area),
                            (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            out = Image()
            out.header.stamp = rospy.Time.now()
            out.height, out.width = dbg.shape[:2]
            out.encoding = "bgr8"
            out.step = out.width * 3
            out.data = dbg.tobytes()
            self.dbg_pub.publish(out)

    # ------------------------------------------------------------ helpers
    def drive(self, lin, ang):
        if self.dry_run:
            rospy.loginfo_throttle(1.0, "[dry-run] would drive lin=%.3f ang=%.3f", lin, ang)
            return
        t = Twist()
        t.linear.x = lin
        t.angular.z = ang
        self.pub.publish(t)

    def stop(self):
        if self.dry_run:
            return
        for _ in range(3):
            self.pub.publish(Twist())
            time.sleep(0.05)

    def fresh_blob(self):
        b = self.blob
        if b is not None and time.time() - b[2] < 0.5:
            return b
        return None

    def _sector_ranges(self, center, half):
        """Valid lidar ranges within +-half (rad) of `center` (rad)."""
        s = self.scan
        if s is None:
            return np.empty(0, np.float32)
        r = np.array(s.ranges, dtype=np.float32)
        ang = s.angle_min + np.arange(len(r)) * s.angle_increment
        d = np.arctan2(np.sin(ang - center), np.cos(ang - center))
        with np.errstate(invalid="ignore"):
            ok = (np.abs(d) <= half) & np.isfinite(r) & \
                 (r > max(s.range_min, 0.02)) & (r < s.range_max)
        return r[ok]

    def _corridor(self, x_max, half_w, x_min=0.03):
        """Lidar points inside the rectangle straight ahead of the robot:
        forward distance x in (x_min, x_max), sideways |y| <= half_w.
        Returns (ranges, lateral_y)."""
        s = self.scan
        if s is None:
            return np.empty(0, np.float32), np.empty(0, np.float32)
        r = np.array(s.ranges, dtype=np.float32)
        ang = s.angle_min + np.arange(len(r)) * s.angle_increment
        d = np.arctan2(np.sin(ang - self.front), np.cos(ang - self.front))
        with np.errstate(invalid="ignore"):
            x = r * np.cos(d)
            y = r * np.sin(d)
            ok = np.isfinite(r) & (r > max(s.range_min, 0.02)) & (r < s.range_max) & \
                 (x > x_min) & (x < x_max) & (np.abs(y) <= half_w)
        return r[ok], y[ok]

    def sector_distance(self, center, half):
        r = self._sector_ranges(center, half)
        return float(np.median(r)) if r.size >= 2 else None

    def free_space(self, center, half):
        """How open a sector is (low percentile of ranges; empty sector = very open)."""
        r = self._sector_ranges(center, half)
        if r.size == 0:
            return 99.0
        return float(np.percentile(r, 10))

    def front_nearest(self):
        """(nearest_range, n_points): k-th smallest valid range straight ahead."""
        r = self._sector_ranges(self.front, self.front_half)
        k = max(1, self.nearest_k)
        if r.size < k:
            return None, int(r.size)
        return float(np.partition(r, k - 1)[k - 1]), int(r.size)

    def obstacle_ahead(self, box_range):
        """Something in the walking corridor that is NOT the box.
        Anything closer than the (tracked) box range minus box_margin counts.
        Returns (nearest_range, mean_lateral_y) or None."""
        r, y = self._corridor(self.avoid_dist, self.corridor_half)
        if box_range is not None:
            keep = r < (box_range - self.box_margin)
            r, y = r[keep], y[keep]
        if r.size < self.obs_pts:
            return None
        return float(np.min(r)), float(np.mean(y))

    def target_now(self):
        """(bearing, dist) if camera sees brown AND lidar sees something there."""
        b = self.fresh_blob()
        if b is None:
            return None
        d = self.sector_distance(self.front - b[0], self.half)
        if d is None or d > self.max_range:
            return None
        return b[0], d

    # ------------------------------------------------------------ calibration
    def calibrate(self):
        rospy.loginfo("CALIBRATE: robot will not move. Put the box 8 cm from the nose "
                      "and read 'front nearest'. Ctrl+C to quit.")
        rate = rospy.Rate(4)
        while not rospy.is_shutdown():
            r = self._sector_ranges(self.front, self.front_half)
            near, n = self.front_nearest()
            cr, _ = self._corridor(self.avoid_dist, self.corridor_half)
            if r.size:
                rospy.loginfo("front nearest=%s m   min=%.3f  n=%d   corridor pts=%d (min %s)",
                              "%.3f" % near if near is not None else "none", r.min(), n,
                              cr.size, "%.3f" % cr.min() if cr.size else "-")
            else:
                rospy.loginfo("front: NO valid lidar points (n=0)  <- box inside blind zone/filtered?")
            rate.sleep()

    # ------------------------------------------------------------ states
    def do_search(self):
        rate = rospy.Rate(10)
        turn = Turn(self)
        rospy.loginfo("SEARCH: rotating to look for a brown box")
        while not rospy.is_shutdown():
            if self.target_now():
                self.stop()
                time.sleep(0.6)                      # confirm while stationary
                t = self.target_now()
                turn.t_last = time.time()
                if t:
                    rospy.loginfo("Box found: bearing %.1f deg, lidar %.2f m",
                                  math.degrees(t[0]), t[1])
                    self.box_range0 = t[1]
                    return "APPROACH"
                continue
            self.drive(0.0, self.search_ang)
            if turn.update(self.search_ang) > 2 * math.pi * 1.1:
                self.stop()
                rospy.logwarn("Full circle, no brown box found. Pausing 5 s, then retrying.")
                time.sleep(5.0)
                turn = Turn(self)
            rate.sleep()
        return "SEARCH"

    def do_approach(self):
        rate = rospy.Rate(10)
        t0 = time.time()
        last_cam = t0
        blind_start = None
        recent = deque()       # (t, nearest) lidar readings of the last hit_window seconds
        closest = None         # closest reading seen inside latch_dist (box "memory")
        closest_t = t0
        box_range = self.box_range0   # tracked distance to the box (lidar metres)
        lin_cmd = 0.0
        prev_t = t0
        obs_count = 0
        rospy.loginfo("APPROACH: LIDAR stops the robot (stop_lidar=%.3f, hard=%.3f), "
                      "avoidance %s", self.stop_lidar, self.hard_stop,
                      "ON" if self.avoid_enable else "OFF")
        while not rospy.is_shutdown():
            now = time.time()
            dt = now - prev_t
            prev_t = now
            if now - t0 > self.approach_timeout:
                self.stop()
                rospy.logwarn("Approach timeout, searching again")
                return "SEARCH"

            # dead-reckon the box range while walking, then correct it from camera+lidar
            if box_range is not None:
                box_range = max(0.0, box_range - lin_cmd * dt)

            b = self.fresh_blob()
            if b is not None:
                last_cam = now
                blind_start = None
                d = self.sector_distance(self.front - b[0], self.half)
                if d is not None and d <= self.max_range:
                    if box_range is None or \
                            (box_range - self.box_margin <= d <= box_range + 0.5):
                        box_range = d      # consistent reading = the box
                    # a reading much CLOSER than the box = something else in front of it:
                    # do not adopt it as the box range

            near, n = self.front_nearest()
            if near is not None:
                recent.append((now, near))
            while recent and now - recent[0][0] > self.hit_window:
                recent.popleft()

            # remember the closest reading inside latch_dist (box flickers in/out of the beam)
            if near is not None and near < self.latch_dist:
                if closest is None or near <= closest + 0.03:
                    closest = near if closest is None else min(closest, near)
                    closest_t = now

            rospy.loginfo_throttle(0.5, "lidar nearest=%s m (n=%d) closest=%s box_range=%s cam=%s",
                                   "%.3f" % near if near is not None else "none", n,
                                   "%.3f" % closest if closest is not None else "-",
                                   "%.2f" % box_range if box_range is not None else "-",
                                   b is not None)

            # ============ OBSTACLE CHECK (before the stop decision) ============
            # Skipped once the box is latched very close: then whatever is ahead IS the box.
            if self.avoid_enable and closest is None:
                obs = self.obstacle_ahead(box_range)
                if obs is not None:
                    obs_count += 1
                    lin_cmd = 0.0
                    self.drive(0.0, 0.0)           # pause while confirming
                    if obs_count >= self.obs_cycles:
                        self.stop()
                        rospy.logwarn("OBSTACLE at %.2f m (lateral %.2f m) -> AVOID",
                                      obs[0], obs[1])
                        return "AVOID"
                    rate.sleep()
                    continue
                obs_count = 0

            # ============ STOP DECISION: LIDAR ONLY ============
            hits = sum(1 for _, v in recent if v <= self.stop_lidar)
            hard = near is not None and near <= self.hard_stop
            vanished = closest is not None and (now - closest_t) > self.vanish_s
            if hard or hits >= self.hit_count or vanished:
                self.stop()
                why = ("hard stop" if hard else
                       "stop distance reached" if hits >= self.hit_count else
                       "box slipped under the beam (last seen at %.3f m)" % closest)
                rospy.loginfo("ARRIVED: %s", why)
                return "WAIT"

            # ============ MOVE ============
            slow = (near is not None and near < self.slow_dist) or \
                   (closest is not None and closest < self.slow_dist)
            speed = self.slow_speed if slow else self.fwd_speed
            if b is not None:
                err = b[0]                               # + = box is to the right
                ang = 0.0
                if abs(err) > self.deadband:
                    ang = max(-self.max_ang, min(self.max_ang, -self.k_turn * err))
                lin = 0.0 if abs(err) > self.turn_in_place else speed
                self.drive(lin, ang)
                lin_cmd = lin
            elif (near is not None and near <= self.commit_dist) or closest is not None:
                # camera lost the box up close: keep walking straight, lidar will stop us
                if blind_start is None:
                    blind_start = now
                if now - blind_start > self.blind_walk_s:
                    self.stop()
                    rospy.logwarn("Walked blind too long, searching again")
                    return "SEARCH"
                self.drive(speed, 0.0)
                lin_cmd = speed
            else:
                self.drive(0.0, 0.0)
                lin_cmd = 0.0
                if now - last_cam > self.lost_timeout:
                    self.stop()
                    rospy.logwarn("Lost the box, searching again")
                    return "SEARCH"
            rate.sleep()
        return "APPROACH"

    def do_avoid(self):
        """Obstacle in the way: turn toward the freer side until the path is clear,
        walk past the obstacle, then go back to SEARCH (rotate + find the box again)."""
        self.stop()
        if self.dry_run:
            rospy.loginfo("[dry-run] would avoid the obstacle (turn to free side, walk past it)")
            time.sleep(1.0)
            return "SEARCH"

        rate = rospy.Rate(10)
        side = math.radians(self.avoid_side_deg)
        for attempt in range(self.avoid_tries):
            # ---- 1. choose the freer side (+ = left / CCW) ----
            left = self.free_space(self.front + side, math.radians(35))
            right = self.free_space(self.front - side, math.radians(35))
            sign = 1.0 if left >= right else -1.0
            rospy.loginfo("AVOID try %d: free left=%.2f right=%.2f -> turning %s",
                          attempt + 1, left, right, "LEFT" if sign > 0 else "RIGHT")

            # ---- 2. rotate in place until the path ahead is clear ----
            turn = Turn(self)
            clear = 0
            turned_ok = False
            while not rospy.is_shutdown():
                r, _ = self._corridor(self.clear_dist, self.corridor_half + 0.04)
                clear = clear + 1 if r.size < self.obs_pts else 0
                if clear >= 3:
                    turned_ok = True
                    break
                self.drive(0.0, sign * self.avoid_ang)
                if turn.update(self.avoid_ang) > math.radians(self.avoid_max_turn):
                    break
                rate.sleep()
            self.stop()
            if not turned_ok:
                rospy.logwarn("AVOID: no clear direction found, going back to search")
                return "SEARCH"
            time.sleep(0.3)

            # ---- 3. walk forward until the obstacle is beside/behind us ----
            side_center = self.front - sign * math.radians(90.0)   # side the obstacle is on
            blocked = False
            t0 = time.time()
            side_ok = 0
            while not rospy.is_shutdown():
                el = time.time() - t0
                r, _ = self._corridor(0.22, self.corridor_half)
                if r.size >= self.obs_pts:
                    rospy.logwarn("AVOID: blocked again while walking past")
                    blocked = True
                    break
                sr = self._sector_ranges(side_center, math.radians(30))
                side_blocked = sr.size >= 2 and float(sr.min()) < self.side_clear
                side_ok = 0 if side_blocked else side_ok + 1
                if (el >= self.bypass_min_s and side_ok >= 10) or el >= self.bypass_s:
                    break
                self.drive(self.avoid_speed, 0.0)
                rate.sleep()
            self.stop()
            if not blocked:
                rospy.loginfo("AVOID: passed the obstacle, searching for the box again")
                return "SEARCH"
        rospy.logwarn("AVOID: still blocked after %d tries, searching", self.avoid_tries)
        return "SEARCH"

    def do_wait(self):
        self.stop()
        end = time.time() + self.wait_s
        rospy.loginfo("WAIT: %.0f s", self.wait_s)
        while time.time() < end and not rospy.is_shutdown():
            rospy.loginfo_throttle(30, "waiting, %.0f s left", end - time.time())
            self.drive(0.0, 0.0)
            time.sleep(0.5)
        return "TURN_AWAY"

    def do_turn_away(self):
        rate = rospy.Rate(10)
        turn = Turn(self)
        target = math.radians(self.turn_away_deg)
        t0 = time.time()
        rospy.loginfo("TURN_AWAY: %.0f deg", self.turn_away_deg)
        while not rospy.is_shutdown():
            self.drive(0.0, self.search_ang)
            if turn.update(self.search_ang) >= target or time.time() - t0 > 40.0:
                break
            rate.sleep()
        self.stop()
        return "SEARCH"

    # ------------------------------------------------------------ main
    def wait_for_inputs(self):
        t0 = time.time()
        while not rospy.is_shutdown() and time.time() - t0 < 15.0:
            if self.scan is not None and (self.calibrate_mode or self.last_img_t is not None):
                return True
            time.sleep(0.2)
        if self.scan is None:
            rospy.logerr("No /scan messages - check lidar (rostopic hz /scan)")
        if not self.calibrate_mode and self.last_img_t is None:
            rospy.logerr("No camera frames - the camera driver is not publishing")
        return False

    def run(self):
        if not self.wait_for_inputs():
            return
        if self.calibrate_mode:
            self.calibrate()
            return
        if not self.dry_run:
            try:
                rospy.wait_for_service("/pug_control/go_home", 3.0)
                rospy.ServiceProxy("/pug_control/go_home", Empty)()
                time.sleep(2.0)
            except Exception as e:
                rospy.logwarn("go_home skipped: %s", e)
        state = "SEARCH"
        while not rospy.is_shutdown():
            state = {"SEARCH": self.do_search, "APPROACH": self.do_approach,
                     "AVOID": self.do_avoid,
                     "WAIT": self.do_wait, "TURN_AWAY": self.do_turn_away}[state]()


if __name__ == "__main__":
    rospy.init_node("brown_box_approach")
    node = BoxApproach()
    rospy.on_shutdown(node.stop)
    try:
        node.run()
    except rospy.ROSInterruptException:
        pass
