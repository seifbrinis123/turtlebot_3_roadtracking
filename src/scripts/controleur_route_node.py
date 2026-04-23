#!/usr/bin/env python3

import rospy
import random
from geometry_msgs.msg import Twist, Vector3
from std_msgs.msg import Int8, Bool, Int8MultiArray

NAV_NONE = 0
NAV_RIGHT = 1
NAV_STRAIGHT = 2
NAV_WRONG_WAY = 3

# class_present indices for reverse arrows
CLS_ARROW_RIGHT_INV = 3
CLS_ARROW_STRAIGHT_RIGHT_INV = 5


def clamp(x, xmin, xmax):
    return max(xmin, min(x, xmax))


class ControleurRoute:
    STATE_SEARCH = 0
    STATE_TRACK = 1

    PARK_OFF = 0
    PARK_ALIGN = 1
    PARK_APPROACH = 2
    PARK_SPIN = 3
    PARK_EXIT = 4

    def __init__(self):
        self.freq = int(rospy.get_param("~freq_control", 10))
        self.rate = rospy.Rate(self.freq)

        # Track gains
        self.kp_ang = float(rospy.get_param("~kp_ang", 0.8))
        self.w_max = float(rospy.get_param("~w_max", 0.30))
        self.v_max = float(rospy.get_param("~v_max", 0.20))
        self.deadband = float(rospy.get_param("~deadband", 0.04))

        # ex filtering
        self.ex_alpha = float(rospy.get_param("~ex_alpha", 0.25))
        self.ex_filt = 0.0

        # slew-rate
        self.w_rate_max = float(rospy.get_param("~w_rate_max", 0.8))
        self.v_rate = float(rospy.get_param("~v_rate", 0.20))
        self._w_prev = 0.0
        self._v_prev = 0.0
        self._t_prev = rospy.Time.now()

        # Search behavior
        self.search_w = float(rospy.get_param("~search_w", -0.20))
        self.detection_timeout = float(rospy.get_param("~detection_timeout", 1.5))
        self.search_to_track_time = float(rospy.get_param("~search_to_track_time", 0.20))
        self.track_to_search_time = float(rospy.get_param("~track_to_search_time", 0.30))

        # Speeds
        self.straight_band = float(rospy.get_param("~straight_band", 0.08))
        self.v_straight = float(rospy.get_param("~v_straight", 0.15))
        self.v_curve = float(rospy.get_param("~v_curve", 0.10))

        # Danger
        self.danger_thr = float(rospy.get_param("~danger_thr", 0.25))
        self.slow_min = float(rospy.get_param("~slow_min", 0.05))
        self.k_danger_gain = float(rospy.get_param("~k_danger_gain", 1.5))

        # Crosswalk stop time
        self.crosswalk_stop_time = float(rospy.get_param("~crosswalk_stop_time", 1.5))
        self.stop_until = rospy.Time(0)

        # Robot near stop
        self.robot_stop_hold = float(rospy.get_param("~robot_stop_hold", 0.3))
        self.robot_stop_until = rospy.Time(0)
        self.robot_near = False

        # Wrongway persistence from class_present
        self.wrongway_persist_time = float(rospy.get_param("~wrongway_persist_time", 1.0))
        self.arrow_inv_present = False
        self._wrongway_since = None

        # U-TURN
        self.u_turn_w = float(rospy.get_param("~u_turn_w", -0.8))
        self.u_turn_angle = float(rospy.get_param("~u_turn_angle", 3.14159))
        self.u_turn_min_time = float(rospy.get_param("~u_turn_min_time", 0.6))
        self.u_turn_active = False
        self.u_turn_until = rospy.Time(0)

        # Random decision when NAV_STRAIGHT appears (optional)
        self.choice_prob_right = float(rospy.get_param("~choice_prob_right", 0.0))  # default off
        self.choice_cooldown = float(rospy.get_param("~choice_cooldown", 2.0))
        self._choice_cooldown_until = rospy.Time(0)
        self.turn_right_time = float(rospy.get_param("~turn_right_time", 1.2))
        self.turn_right_w = float(rospy.get_param("~turn_right_w", 0.35))
        self.turn_right_v = float(rospy.get_param("~turn_right_v", 0.06))
        self.turn_right_active = False
        self.turn_right_until = rospy.Time(0)

        # ---------------- Parking FSM params ----------------
        self.park_enable = bool(rospy.get_param("~park_enable", True))
        self.park_right_persist = float(rospy.get_param("~park_right_persist", 0.8))
        self.park_seen_timeout = float(rospy.get_param("~park_seen_timeout", 0.8))

        self.park_kp = float(rospy.get_param("~park_kp", 0.75))
        self.park_v = float(rospy.get_param("~park_v", 0.04))
        self.park_align_band = float(rospy.get_param("~park_align_band", 0.12))
        self.park_align_min_time = float(rospy.get_param("~park_align_min_time", 0.50))

        # ---------- Parking distance params ----------
        # park_dist_max : on ne decide de parker que si la distance <= cette valeur
        #                 (ex 0.80 = le parking doit etre deja assez proche pour qu on
        #                  se lance dedans). Si le parking apparait tres loin (dist=1)
        #                  on attend qu il se rapproche.
        self.park_dist_max = float(rospy.get_param("~park_dist_max", 0.80))

        # park_dist_parked : quand la distance descend en dessous de ce seuil
        #                    on considere le robot comme bien garre et on
        #                    enchaine SPIN -> EXIT.
        #                    (ex 0.25 = le masque parking occupe une bonne
        #                     fraction de l image => on est dedans)
        self.park_dist_parked = float(rospy.get_param("~park_dist_parked", 0.25))

        # Filtrage de la distance pour eviter les sauts
        self.park_dist_alpha = float(rospy.get_param("~park_dist_alpha", 0.3))
        self._park_dist_filt = 1.0   # initialement loin

        # Timeout de securite : si on est en APPROACH depuis plus de X secondes
        # sans atteindre park_dist_parked on annule le parking.
        self.park_approach_timeout = float(rospy.get_param("~park_approach_timeout", 8.0))

        # Ancien park_lost_timeout garde comme fallback si le detecteur
        # perd le masque pendant l approche.
        self.park_lost_timeout = float(rospy.get_param("~park_lost_timeout", 2.5))

        self.park_spin_w = float(rospy.get_param("~park_spin_w", 0.60))
        self.park_spin_time = float(rospy.get_param("~park_spin_time", 2.2))
        self.park_exit_v = float(rospy.get_param("~park_exit_v", 0.06))
        self.park_exit_time = float(rospy.get_param("~park_exit_time", 1.5))

        # Parking signals (from detector)
        #   park_ex       : erreur horizontale du centre du parking
        #   park_distance : distance normalisee 0..1 (publiee par le detecteur)
        #   park_seen     : True si le detecteur voit le masque parking
        self.park_ex = 0.0
        self.park_distance = 1.0   # par defaut loin
        self.park_seen = False
        self.park_right = False
        self._park_seen_stamp = rospy.Time(0)
        self._park_right_since = None
        self._park_lost_since = None

        self.park_state = self.PARK_OFF
        self.park_align_start = rospy.Time(0)
        self.park_approach_start = rospy.Time(0)
        self.park_spin_until = rospy.Time(0)
        self.park_exit_until = rospy.Time(0)

        # Detector state (route)
        self.ex = 0.0
        self.danger = 0.0
        self.found = False
        self.last_detection_time = rospy.Time.now()
        self.detector_ready = False

        # Nav state
        self.nav_state = NAV_NONE
        self.prev_nav_state = NAV_NONE

        # FSM (route)
        self.state = self.STATE_SEARCH
        self.route_visible_since = None
        self.route_lost_since = None

        # ROS I/O
        self.pub = rospy.Publisher("cmd_vel", Twist, queue_size=1)
        self.sub_route = rospy.Subscriber("/route_error", Vector3, self.cb_route, queue_size=10)
        self.sub_nav = rospy.Subscriber("/nav_state", Int8, self.cb_nav, queue_size=10)
        self.sub_cross = rospy.Subscriber("/crosswalk", Bool, self.cb_cross, queue_size=10)
        self.sub_present = rospy.Subscriber("/class_present", Int8MultiArray, self.cb_present, queue_size=10)
        self.sub_robot_near = rospy.Subscriber("/robot_near", Bool, self.cb_robot_near, queue_size=10)

        self.sub_parking_err = rospy.Subscriber("/parking_error", Vector3, self.cb_parking_err, queue_size=10)
        self.sub_parking_right = rospy.Subscriber("/parking_right", Bool, self.cb_parking_right, queue_size=10)

        self.vel = Twist()
        rospy.loginfo("ControleurRoute init (parking par distance, bien garre sur dist < %.2f)", self.park_dist_parked)

    # ---------------- Callbacks ----------------

    def cb_robot_near(self, msg):
        self.robot_near = bool(msg.data)
        if self.robot_near:
            self.robot_stop_until = rospy.Time.now() + rospy.Duration(self.robot_stop_hold)

    def cb_present(self, msg):
        data = list(msg.data)
        inv_right = (len(data) > CLS_ARROW_RIGHT_INV and int(data[CLS_ARROW_RIGHT_INV]) == 1)
        inv_straight = (len(data) > CLS_ARROW_STRAIGHT_RIGHT_INV and int(data[CLS_ARROW_STRAIGHT_RIGHT_INV]) == 1)
        self.arrow_inv_present = (inv_right or inv_straight)

    def cb_route(self, msg):
        if not self.detector_ready:
            rospy.loginfo("Detector ready (first /route_error received)")
            self.detector_ready = True

        self.ex = float(msg.x)
        self.danger = float(msg.y)
        self.found = (float(msg.z) >= 0.5)

        if self.found:
            self.last_detection_time = rospy.Time.now()

    def cb_nav(self, msg):
        self.nav_state = int(msg.data)

    def cb_cross(self, msg):
        if bool(msg.data):
            self.stop_until = rospy.Time.now() + rospy.Duration(self.crosswalk_stop_time)
            rospy.logwarn("Crosswalk trigger -> STOP for %.1fs", self.crosswalk_stop_time)

    def cb_parking_err(self, msg):
        """
        Le detecteur publie Vector3(park_ex, park_distance, seen).
        park_distance est deja normalisee 0..1 par le detecteur.
        """
        self.park_ex = float(msg.x)
        self.park_distance = float(msg.y)   # 0=proche, 1=loin
        self.park_seen = (float(msg.z) >= 0.5)
        if self.park_seen:
            self._park_seen_stamp = rospy.Time.now()

    def cb_parking_right(self, msg):
        self.park_right = bool(msg.data)

    # ---------------- Helpers ----------------

    def apply_cmd(self, v, w):
        self.vel.linear.x = v
        self.vel.angular.z = w
        self.pub.publish(self.vel)

    def w_slew_limit(self, w_cmd, now):
        dt = (now - self._t_prev).to_sec()
        if dt <= 0.0:
            return clamp(w_cmd, -self.w_max, self.w_max)
        max_dw = self.w_rate_max * dt
        w = self._w_prev + clamp(w_cmd - self._w_prev, -max_dw, max_dw)
        self._w_prev = w
        self._t_prev = now
        return clamp(w, -self.w_max, self.w_max)

    def v_slew_limit(self, v_cmd, now):
        dt = (now - self._t_prev).to_sec()
        if dt <= 0.0:
            v = clamp(v_cmd, -self.v_max, self.v_max)
            self._v_prev = v
            return v
        max_dv = self.v_rate * dt
        v = self._v_prev + clamp(v_cmd - self._v_prev, -max_dv, max_dv)
        v = clamp(v, -self.v_max, self.v_max)
        self._v_prev = v
        return v

    def is_route_visible(self):
        dt = (rospy.Time.now() - self.last_detection_time).to_sec()
        return self.found and (dt < self.detection_timeout)

    def parking_seen_recent(self, now):
        return (now - self._park_seen_stamp).to_sec() <= self.park_seen_timeout

    def filtered_park_distance(self):
        """
        Retourne la distance filtree (exponential moving average).
        On ne met a jour le filtre que quand le detecteur voit le parking.
        """
        if self.park_seen:
            a = clamp(self.park_dist_alpha, 0.0, 1.0)
            self._park_dist_filt = (1.0 - a) * self._park_dist_filt + a * self.park_distance
        return self._park_dist_filt

    def update_state_route(self, visible, now):
        if visible:
            self.route_lost_since = None
            if self.route_visible_since is None:
                self.route_visible_since = now
            if self.state == self.STATE_SEARCH:
                if (now - self.route_visible_since).to_sec() >= self.search_to_track_time:
                    self.state = self.STATE_TRACK
                    rospy.loginfo("STATE -> TRACK")
        else:
            self.route_visible_since = None
            if self.route_lost_since is None:
                self.route_lost_since = now
            if self.state == self.STATE_TRACK:
                if (now - self.route_lost_since).to_sec() >= self.track_to_search_time:
                    self.state = self.STATE_SEARCH
                    rospy.logwarn("STATE -> SEARCH")

    def start_u_turn(self, now):
        dur = max(self.u_turn_min_time, self.u_turn_angle / max(1e-3, abs(self.u_turn_w)))
        self.u_turn_active = True
        self.u_turn_until = now + rospy.Duration(dur)
        rospy.logwarn("U-TURN start: %.2fs (w=%.2f)", dur, self.u_turn_w)

    def update_wrongway_persistence(self, now):
        if self.arrow_inv_present:
            if self._wrongway_since is None:
                self._wrongway_since = now
            if (now - self._wrongway_since).to_sec() >= self.wrongway_persist_time:
                if not self.u_turn_active:
                    rospy.logwarn("reverse arrow persistent -> start U-TURN")
                    self.start_u_turn(now)
                    self._wrongway_since = None
        else:
            self._wrongway_since = None

    def maybe_random_turn_on_straight_arrow(self, now):
        if self.choice_prob_right <= 0.0:
            return
        rising_straight = (self.prev_nav_state != NAV_STRAIGHT) and (self.nav_state == NAV_STRAIGHT)
        if not rising_straight:
            return
        if now < self._choice_cooldown_until:
            return
        self._choice_cooldown_until = now + rospy.Duration(self.choice_cooldown)
        if random.random() < self.choice_prob_right:
            self.turn_right_active = True
            self.turn_right_until = now + rospy.Duration(self.turn_right_time)
            rospy.logwarn("RANDOM: TURN RIGHT start for %.2fs", self.turn_right_time)
        else:
            rospy.loginfo("RANDOM: GO STRAIGHT")

    # ---------------- Parking FSM ----------------

    def update_parking_trigger(self, now):
        """
        On declanche le parking uniquement si :
          1) park_right persistant depuis park_right_persist secondes
          2) parking vu recemment (parking_seen_recent)
          3) la distance filtree <= park_dist_max  (le parking est assez proche)
        """
        if not self.park_enable:
            return False

        dist = self.filtered_park_distance()

        if self.park_right and self.parking_seen_recent(now) and (dist <= self.park_dist_max):
            if self._park_right_since is None:
                self._park_right_since = now
            if (now - self._park_right_since).to_sec() >= self.park_right_persist:
                rospy.loginfo("PARK trigger: dist_filt=%.2f (<= max=%.2f)", dist, self.park_dist_max)
                return True
        else:
            self._park_right_since = None
        return False

    def parking_step(self, now):
        """
        FSM parking.  Retourne True si elle a consomme le cycle (skip route control).

        Changements par rapport a l ancien code :
          - TRIGGER  : verifie aussi dist <= park_dist_max
          - APPROACH : on avance tant que dist > park_dist_parked
                       quand dist <= park_dist_parked  =>  bien garre  =>  SPIN
          - On garde un timeout de securite (park_approach_timeout) pour eviter
            de tourner en rond indefiniment si la distance ne descend pas.
        """
        if self.park_state == self.PARK_OFF:
            if self.update_parking_trigger(now):
                self.park_state = self.PARK_ALIGN
                self.park_align_start = now
                self._park_lost_since = None
                self._park_dist_filt = self.park_distance if self.park_seen else 1.0
                rospy.logwarn("PARK enter -> ALIGN  (dist_filt=%.2f)", self._park_dist_filt)
                return True
            return False

        # ---- surveillance commune ALIGN / APPROACH : perdre le parking trop longtemps ----
        if self.park_state in (self.PARK_ALIGN, self.PARK_APPROACH):
            if self.parking_seen_recent(now):
                self._park_lost_since = None
            else:
                if self._park_lost_since is None:
                    self._park_lost_since = now
                if self.park_state == self.PARK_ALIGN:
                    if (now - self._park_lost_since).to_sec() >= self.park_lost_timeout:
                        rospy.logwarn("PARK lost too long in ALIGN -> cancel parking")
                        self.park_state = self.PARK_OFF
                        return False

        # ---- ALIGN : tourner pour centrer le parking dans le champ de vision ----
        if self.park_state == self.PARK_ALIGN:
            if not self.park_seen:
                # on ne voit pas le parking => on tourne doucement a droite pour le retrouver
                w = clamp(-0.25, -self.w_max, self.w_max)
                w = self.w_slew_limit(w, now)
                self.apply_cmd(0.0, w)
                return True

            # servo sur park_ex
            w_cmd = -self.park_kp * self.park_ex
            w_cmd = clamp(w_cmd, -self.w_max, self.w_max)
            w_cmd = self.w_slew_limit(w_cmd, now)
            self.apply_cmd(0.0, w_cmd)

            centered = (abs(self.park_ex) <= self.park_align_band)
            if centered:
                if (now - self.park_align_start).to_sec() >= self.park_align_min_time:
                    self.park_state = self.PARK_APPROACH
                    self.park_approach_start = now
                    self._park_lost_since = None
                    rospy.logwarn("PARK centered -> APPROACH (dist_filt=%.2f)", self.filtered_park_distance())
            else:
                self.park_align_start = now   # reinitialiser le timer tant qu on n est pas centre
            return True

        # ---- APPROACH : on avance en regardant la distance ----
        if self.park_state == self.PARK_APPROACH:
            dist = self.filtered_park_distance()

            # --- timeout de securite total de l approche ---
            if (now - self.park_approach_start).to_sec() >= self.park_approach_timeout:
                rospy.logwarn("PARK APPROACH timeout (%.1fs) sans atteindre dist_parked -> cancel",
                              self.park_approach_timeout)
                self.park_state = self.PARK_OFF
                return False

            # --- bien garre : distance assez faible ---
            if self.park_seen and dist <= self.park_dist_parked:
                rospy.logwarn("PARK bien garre !  dist_filt=%.2f (<= parked=%.2f) -> SPIN",
                              dist, self.park_dist_parked)
                self.park_state = self.PARK_SPIN
                self.park_spin_until = now + rospy.Duration(self.park_spin_time)
                return True

            # --- parking vu : avancer tout en centrant ---
            if self.park_seen:
                self._park_lost_since = None
                w_cmd = -self.park_kp * self.park_ex
                w_cmd = clamp(w_cmd, -self.w_max, self.w_max)
                w_cmd = self.w_slew_limit(w_cmd, now)
                v_cmd = clamp(self.park_v, 0.0, self.v_max)
                v_cmd = self.v_slew_limit(v_cmd, now)
                self.apply_cmd(v_cmd, w_cmd)
                return True

            # --- parking perdu pendant l approche ---
            if self._park_lost_since is None:
                self._park_lost_since = now

            lost_dt = (now - self._park_lost_since).to_sec()

            # Si on a approche assez longtemps ET qu on a perdu le parking
            # depuis park_lost_timeout => on suppose qu on est a l interieur
            approach_dt = (now - self.park_approach_start).to_sec()
            if approach_dt >= 1.5 and lost_dt >= self.park_lost_timeout:
                rospy.logwarn("PARK perdu apres approche suffisante -> assume inside -> SPIN")
                self.park_state = self.PARK_SPIN
                self.park_spin_until = now + rospy.Duration(self.park_spin_time)
                return True

            # Sinon on continue a avancer doucement (gap court)
            v_cmd = clamp(self.park_v, 0.0, self.v_max)
            v_cmd = self.v_slew_limit(v_cmd, now)
            self.apply_cmd(v_cmd, 0.0)
            return True

        # ---- SPIN : rotation 180 degres ----
        if self.park_state == self.PARK_SPIN:
            if now < self.park_spin_until:
                w = clamp(self.park_spin_w, -self.w_max, self.w_max)
                w = self.w_slew_limit(w, now)
                self.apply_cmd(0.0, w)
                return True
            rospy.logwarn("PARK spin done -> EXIT")
            self.park_state = self.PARK_EXIT
            self.park_exit_until = now + rospy.Duration(self.park_exit_time)
            return True

        # ---- EXIT : sortir du parking puis reprendre la route ----
        if self.park_state == self.PARK_EXIT:
            if now < self.park_exit_until:
                v = clamp(self.park_exit_v, 0.0, self.v_max)
                v = self.v_slew_limit(v, now)
                self.apply_cmd(v, 0.0)
                return True
            rospy.logwarn("PARK exit done -> reprend search de la route")
            self.park_state = self.PARK_OFF
            # on force un retour en SEARCH pour retrouver la route
            self.state = self.STATE_SEARCH
            self.route_visible_since = None
            return False

        # fallback
        self.park_state = self.PARK_OFF
        return False

    # ---------------- Main loop ----------------

    def run(self):
        rospy.loginfo("Controller start, waiting detector...")
        start = rospy.Time.now()

        while not rospy.is_shutdown() and not self.detector_ready:
            if (rospy.Time.now() - start).to_sec() > 30.0:
                rospy.logerr("Timeout: no /route_error after 30s")
                return
            self.apply_cmd(0.0, 0.0)
            self.rate.sleep()

        rospy.loginfo("Control loop running")

        while not rospy.is_shutdown():
            now = rospy.Time.now()

            # Stop if robot_near (hold)
            if now < self.robot_stop_until:
                self.apply_cmd(0.0, 0.0)
                self.prev_nav_state = self.nav_state
                self.rate.sleep()
                continue

            # Stop at crosswalk
            if now < self.stop_until:
                self.apply_cmd(0.0, 0.0)
                self.prev_nav_state = self.nav_state
                self.rate.sleep()
                continue

            # Wrong way persistence -> U-turn
            self.update_wrongway_persistence(now)

            # Execute U-turn
            if self.u_turn_active:
                if now < self.u_turn_until:
                    w = clamp(self.u_turn_w, -self.w_max, self.w_max)
                    self.apply_cmd(0.0, w)
                    self.prev_nav_state = self.nav_state
                    self.rate.sleep()
                    continue
                self.u_turn_active = False
                rospy.logwarn("U-TURN done")

            # Execute random right turn (optional)
            if self.turn_right_active:
                if now < self.turn_right_until:
                    w = clamp(self.turn_right_w, -self.w_max, self.w_max)
                    v = clamp(self.turn_right_v, 0.0, self.v_max)
                    self.apply_cmd(v, w)
                    self.prev_nav_state = self.nav_state
                    self.rate.sleep()
                    continue
                self.turn_right_active = False
                rospy.loginfo("RANDOM: TURN RIGHT done")

            # Parking FSM has priority over route control
            if self.parking_step(now):
                self.prev_nav_state = self.nav_state
                self.rate.sleep()
                continue

            # Route FSM
            visible = self.is_route_visible()
            self.update_state_route(visible, now)

            # Random decision when arrow_straight_right appears (optional)
            self.maybe_random_turn_on_straight_arrow(now)

            # SEARCH
            if self.state == self.STATE_SEARCH:
                v = 0.0
                w = clamp(self.search_w, -self.w_max, self.w_max)
                w = self.w_slew_limit(w, now)
                self._v_prev = 0.0
                self.apply_cmd(v, w)
                self.prev_nav_state = self.nav_state
                self.rate.sleep()
                continue

            # TRACK
            raw_ex = 0.0 if abs(self.ex) < self.deadband else self.ex

            if self.ex_alpha > 0.0:
                a = clamp(self.ex_alpha, 0.0, 1.0)
                self.ex_filt = (1.0 - a) * self.ex_filt + a * raw_ex
                ex = self.ex_filt
            else:
                ex = raw_ex

            w_cmd = -self.kp_ang * ex

            if abs(ex) <= self.straight_band:
                v_cmd = self.v_straight
            else:
                v_cmd = self.v_curve

            if self.danger > self.danger_thr:
                v_cmd = max(self.slow_min, v_cmd * (1.0 - self.danger))
                w_cmd *= (1.0 + self.k_danger_gain * self.danger)

            w_cmd = clamp(w_cmd, -self.w_max, self.w_max)
            v_cmd = clamp(v_cmd, -self.v_max, self.v_max)

            w_cmd = self.w_slew_limit(w_cmd, now)
            v_cmd = self.v_slew_limit(v_cmd, now)

            self.apply_cmd(v_cmd, w_cmd)
            self.prev_nav_state = self.nav_state
            self.rate.sleep()

        self.apply_cmd(0.0, 0.0)



if __name__ == "__main__":
    rospy.init_node("controleur_route_node", anonymous=False)
    ControleurRoute().run()