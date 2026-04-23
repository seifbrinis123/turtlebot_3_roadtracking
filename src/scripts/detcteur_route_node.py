#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time
import cv2
import numpy as np
import rospy

from cv_bridge import CvBridge
from sensor_msgs.msg import CompressedImage
from geometry_msgs.msg import Vector3
from std_msgs.msg import Bool, Int8
from std_msgs.msg import Int8MultiArray, Float32MultiArray
from ultralytics import YOLO

NAV_NONE = 0
NAV_RIGHT = 1
NAV_STRAIGHT = 2
NAV_WRONG_WAY = 3


class DetecteurRoute:
    def __init__(self):
        self.bridge = CvBridge()

        # ---------- Params ----------
        self.target_size = int(rospy.get_param("~target_size", 128))
        self.conf_threshold = float(rospy.get_param("~conf_threshold", 0.25))
        self.display = bool(rospy.get_param("~display", False))
        self.log_period = float(rospy.get_param("~log_period", 0.5))

        # Route
        self.roi_y0 = float(rospy.get_param("~roi_y0", 0.60))
        self.hline_y = float(rospy.get_param("~hline_y", 0.55))
        self.hline_thickness = int(rospy.get_param("~hline_thickness", 3))
        self.min_intersection_pix = int(rospy.get_param("~min_intersection_pix", 15))

        # Crosswalk: dedicated hline + oneshot + cooldown
        self.crosswalk_conf_min = float(rospy.get_param("~crosswalk_conf_min", 0.45))
        self.cross_hline_y = float(rospy.get_param("~cross_hline_y", 0.93))
        self.cross_hline_thickness = int(rospy.get_param("~cross_hline_thickness", 6))
        self.cross_min_intersection_pix = int(rospy.get_param("~cross_min_intersection_pix", 30))
        self.crosswalk_cooldown = float(rospy.get_param("~crosswalk_cooldown", 5.0))
        self._cross_prev_seen = False
        self._cross_cooldown_until = 0.0

        # Robot near: same idea as crosswalk (bottom hline intersection)
        self.robot_conf_min = float(rospy.get_param("~robot_conf_min", 0.45))
        self.robot_hline_y = float(0.5)
        self.robot_hline_thickness = int(rospy.get_param("~robot_hline_thickness", self.cross_hline_thickness))
        self.robot_min_intersection_pix = int(rospy.get_param("~robot_min_intersection_pix", self.cross_min_intersection_pix))

        # ------------------ NEW: Parking params (servo-visuel) ------------------
        self.parking_conf_min = float(rospy.get_param("~parking_conf_min", 0.45))
        # ligne basse pour dire "je suis dedans"
        self.parking_hline_y = float(rospy.get_param("~parking_hline_y", 0.90))
        self.parking_hline_thickness = int(rospy.get_param("~parking_hline_thickness", 6))
        self.parking_min_intersection_pix = int(rospy.get_param("~parking_min_intersection_pix", 60))

        # trigger oneshot + cooldown (optionnel)
        self.parking_cooldown = float(rospy.get_param("~parking_cooldown", 8.0))
        self._park_prev_seen = False
        self._park_cooldown_until = 0.0
        # ----------------------------------------------------------------------

        # Nav
        self.nav_conf_min = float(rospy.get_param("~nav_conf_min", 0.40))
        self.nav_hold_time = float(rospy.get_param("~nav_hold_time", 1.0))
        self._nav_until = 0.0
        self._nav_state_hold = NAV_NONE

        # Wrong way ONLY if arrow_right_reverse persists
        self.wrongway_persist_time = float(rospy.get_param("~wrongway_persist_time", 2.5))
        self._wrongway_since = None

        # ---------- Model ----------
        self.model_path = rospy.get_param(
            "~model_path",
            "/home/ubuntu/catkin_ws/src/roadtracking/src/scripts/best.onnx"
        )
        rospy.loginfo("Loading YOLO SEG: %s", self.model_path)
        self.model = YOLO(self.model_path, task="segment")
        rospy.loginfo("Model loaded")

        # ---------- Classes ----------
        self.ID2NAME = {
            0: "Road",
            1: "Tree",
            2: "arrow_right",
            3: "arrow_right_reverse",
            4: "arrow_straight_right",
            5: "arrow_straight_right_reverse",
            6: "crosswalk",
            7: "line_yellow",
            8: "parking",
            9: "robot",
            10: "traffic_light",
        }
        self.NC = 11

        # IDs used by logic
        self.ROUTE_ID = 0
        self.ARROW_RIGHT_ID = 2
        self.ARROW_RIGHT_INV_ID = 3
        self.ARROW_STRAIGHT_RIGHT_ID = 4
        self.ARROW_STRAIGHT_RIGHT_INV_ID = 5
        self.CROSSWALK_ID = 6
        self.PARKING_ID = 8  # ? NEW
        self.ROBOT_ID = 9
        self.TRAFFIC_LIGHT_ID = 10

        # ---------- ROS I/O ----------
        self.sub = rospy.Subscriber(
            "/raspicam_node/image/compressed",
            CompressedImage,
            self.camera_callback,
            queue_size=1,
            buff_size=2**24
        )

        self.pub_err = rospy.Publisher("/route_error", Vector3, queue_size=10)
        self.pub_cross = rospy.Publisher("/crosswalk", Bool, queue_size=10)
        self.pub_nav = rospy.Publisher("/nav_state", Int8, queue_size=10)

        self.pub_present = rospy.Publisher("/class_present", Int8MultiArray, queue_size=10)
        self.pub_maxconf = rospy.Publisher("/class_maxconf", Float32MultiArray, queue_size=10)

        self.pub_robot_near = rospy.Publisher("/robot_near", Bool, queue_size=10)

        # ------------------ NEW: Parking topics ------------------
        # parking_error: x=ex_parking (-1..1), y=close(0/1), z=seen(0/1)
        self.pub_parking_err = rospy.Publisher("/parking_error", Vector3, queue_size=10)
        # trigger oneshot (comme crosswalk)
        self.pub_parking = rospy.Publisher("/parking_trigger", Bool, queue_size=10)
        # ---------------------------------------------------------

        # ---------- Perf/log ----------
        self.last_time = time.time()
        self.fps = 0.0
        self._last_log = time.time()

        rospy.loginfo("DetecteurRoute ready (UPDATED classes + parking)")

    def log(self, msg, *args):
        if time.time() - self._last_log > self.log_period:
            self._last_log = time.time()
            rospy.loginfo(msg, *args)

    def preprocess(self, frame):
        h, w = frame.shape[:2]
        m = max(h, w)
        square = np.zeros((m, m, 3), dtype=np.uint8)
        square[(m - h) // 2:(m - h) // 2 + h, (m - w) // 2:(m - w) // 2 + w] = frame
        return cv2.resize(square, (self.target_size, self.target_size))

    def camera_callback(self, msg):
        try:
            self.detect(msg)
        except Exception as e:
            rospy.logerr_throttle(1.0, "detect() crash: %s", str(e))
            self.pub_err.publish(Vector3(0.0, 0.0, 0.0))
            self.pub_cross.publish(Bool(False))
            self.pub_nav.publish(Int8(NAV_NONE))
            self.pub_present.publish(Int8MultiArray(data=[0] * self.NC))
            self.pub_maxconf.publish(Float32MultiArray(data=[0.0] * self.NC))
            self.pub_robot_near.publish(Bool(False))

            # NEW: safe defaults
            self.pub_parking_err.publish(Vector3(0.0, 0.0, 0.0))
            self.pub_parking.publish(Bool(False))

            self._wrongway_since = None

    @staticmethod
    def make_hline(H, W, y_frac, thickness):
        y_line = int(np.clip(y_frac, 0.0, 1.0) * H)
        y0 = max(0, y_line - thickness // 2)
        y1 = min(H, y0 + thickness)
        hline = np.zeros((H, W), dtype=np.uint8)
        hline[y0:y1, :] = 255
        return hline, y0, y1

    def detect(self, msg):
        now = time.time()
        dt = now - self.last_time
        if dt > 0:
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt)
        self.last_time = now

        frame = self.bridge.compressed_imgmsg_to_cv2(msg, "bgr8")
        img = self.preprocess(frame)

        results = self.model.predict(img, imgsz=self.target_size, conf=self.conf_threshold, verbose=False)
        res = results[0]

        H, W = img.shape[:2]
        cx_img = W // 2

        ex = 0.0
        danger = 0.0
        found = 0.0

        if res.masks is None or res.boxes is None:
            self.log("YOLO: no masks | fps=%.1f", self.fps)
            self.pub_err.publish(Vector3(0.0, 0.0, 0.0))
            self.pub_cross.publish(Bool(False))
            self.pub_nav.publish(Int8(NAV_NONE))
            self.pub_present.publish(Int8MultiArray(data=[0] * self.NC))
            self.pub_maxconf.publish(Float32MultiArray(data=[0.0] * self.NC))
            self.pub_robot_near.publish(Bool(False))

            # NEW: parking defaults
            self.pub_parking_err.publish(Vector3(0.0, 0.0, 0.0))
            self.pub_parking.publish(Bool(False))

            self._wrongway_since = None
            return

        masks = res.masks.data.cpu().numpy()
        classes = res.boxes.cls.cpu().numpy().astype(int)
        confs = res.boxes.conf.cpu().numpy()

        # Presence arrays
        present = [0] * self.NC
        maxconf = [0.0] * self.NC
        for c, cf in zip(classes, confs):
            if 0 <= int(c) < self.NC:
                present[int(c)] = 1
                if float(cf) > maxconf[int(c)]:
                    maxconf[int(c)] = float(cf)

        self.pub_present.publish(Int8MultiArray(data=present))
        self.pub_maxconf.publish(Float32MultiArray(data=maxconf))

        cls_names = [self.ID2NAME.get(int(c), str(int(c))) for c in classes]
        self.log("YOLO: N=%d cls=%s fps=%.1f", len(classes), cls_names, self.fps)

        # Route mask
        road_bin = np.zeros((H, W), dtype=np.uint8)
        route_idx = np.where(classes == self.ROUTE_ID)[0]
        if len(route_idx) > 0:
            areas = [np.sum(masks[i]) for i in route_idx]
            i_best = int(route_idx[int(np.argmax(areas))])
            road_bin[masks[i_best] > 0.5] = 255

        # danger bottom ROI
        roi_y = int(self.roi_y0 * H)
        roi_area = max(1, (H - roi_y) * W)
        if np.any(road_bin):
            road_low = road_bin.copy()
            road_low[:roi_y, :] = 0
            pix_low = int(np.count_nonzero(road_low))
            danger = float(np.clip(pix_low / float(roi_area), 0.0, 1.0))
        else:
            danger = 0.0

        # ex horizon intersection
        hline, hy0, hy1 = self.make_hline(H, W, self.hline_y, self.hline_thickness)
        inter = cv2.bitwise_and(road_bin, hline)
        inter_pix = int(np.count_nonzero(inter))

        if inter_pix >= self.min_intersection_pix:
            M = cv2.moments(inter)
            if M["m00"] != 0:
                X = int(M["m10"] / M["m00"])
                found = 1.0
                ex = float((X - cx_img) / float(cx_img))
                ex = float(np.clip(ex, -1.0, 1.0))
            else:
                found = 0.0
                ex = 0.0
        else:
            found = 0.0
            ex = 0.0

        self.pub_err.publish(Vector3(ex, danger, found))

        # Crosswalk oneshot + cooldown
        cross_seen_now = False
        cross_idx = np.where(classes == self.CROSSWALK_ID)[0]
        cross_hline, cy0, cy1 = self.make_hline(H, W, self.cross_hline_y, self.cross_hline_thickness)

        for i in cross_idx:
            if float(confs[i]) < self.crosswalk_conf_min:
                continue
            cross_bin = np.zeros((H, W), dtype=np.uint8)
            cross_bin[masks[i] > 0.5] = 255

            cinter = cv2.bitwise_and(cross_bin, cross_hline)
            cinter_pix = int(np.count_nonzero(cinter))
            if cinter_pix >= self.cross_min_intersection_pix:
                cross_seen_now = True
                break

        trigger = False
        if (not self._cross_prev_seen) and cross_seen_now and (now >= self._cross_cooldown_until):
            trigger = True
            self._cross_cooldown_until = now + self.crosswalk_cooldown

        self._cross_prev_seen = cross_seen_now
        self.pub_cross.publish(Bool(trigger))

        # Robot near
        robot_near = False
        robot_idx = np.where(classes == self.ROBOT_ID)[0]
        robot_hline, ry0, ry1 = self.make_hline(H, W, self.robot_hline_y, self.robot_hline_thickness)

        for i in robot_idx:
            if float(confs[i]) < self.robot_conf_min:
                continue
            robot_bin = np.zeros((H, W), dtype=np.uint8)
            robot_bin[masks[i] > 0.5] = 255

            rinter = cv2.bitwise_and(robot_bin, robot_hline)
            rinter_pix = int(np.count_nonzero(rinter))
            if rinter_pix >= self.robot_min_intersection_pix:
                robot_near = True
                break

        self.pub_robot_near.publish(Bool(robot_near))

        # ------------------ NEW: Parking servo-visuel ------------------
        park_seen = False
        park_ex = 0.0
        park_close = False

        parking_idx = np.where(classes == self.PARKING_ID)[0]
        park_hline, py0, py1 = self.make_hline(H, W, self.parking_hline_y, self.parking_hline_thickness)

        if len(parking_idx) > 0:
            # prendre le parking le plus grand = plus stable
            areas = [np.sum(masks[i]) for i in parking_idx]
            i_best = int(parking_idx[int(np.argmax(areas))])

            if float(confs[i_best]) >= self.parking_conf_min:
                park_bin = np.zeros((H, W), dtype=np.uint8)
                park_bin[masks[i_best] > 0.5] = 255

                # centroïde
                M = cv2.moments(park_bin)
                if M["m00"] != 0:
                    Xp = int(M["m10"] / M["m00"])
                    park_ex = float((Xp - cx_img) / float(cx_img))
                    park_ex = float(np.clip(park_ex, -1.0, 1.0))
                    park_seen = True

                # proximité: intersection sur la ligne basse
                pinter = cv2.bitwise_and(park_bin, park_hline)
                pinter_pix = int(np.count_nonzero(pinter))
                if pinter_pix >= self.parking_min_intersection_pix:
                    park_close = True

        # publish error en continu
        self.pub_parking_err.publish(Vector3(park_ex, 1.0 if park_close else 0.0, 1.0 if park_seen else 0.0))

        # trigger oneshot (si vu ET proche) + cooldown
        park_trigger = False
        park_seen_now = bool(park_seen and park_close)

        if (not self._park_prev_seen) and park_seen_now and (now >= self._park_cooldown_until):
            park_trigger = True
            self._park_cooldown_until = now + self.parking_cooldown

        self._park_prev_seen = park_seen_now
        self.pub_parking.publish(Bool(park_trigger))
        # -------------------------------------------------------------

        # Nav state
        def any_cls_with_conf(cls_id, thr):
            idx = np.where(classes == cls_id)[0]
            for k in idx:
                if float(confs[k]) >= thr:
                    return True
            return False

        right = any_cls_with_conf(self.ARROW_RIGHT_ID, self.nav_conf_min)
        straight = any_cls_with_conf(self.ARROW_STRAIGHT_RIGHT_ID, self.nav_conf_min)

        wrong_raw = (
            any_cls_with_conf(self.ARROW_RIGHT_INV_ID, self.nav_conf_min) or
            any_cls_with_conf(self.ARROW_STRAIGHT_RIGHT_INV_ID, self.nav_conf_min)
        )

        wrong = False
        if wrong_raw:
            if self._wrongway_since is None:
                self._wrongway_since = now
            if (now - self._wrongway_since) >= self.wrongway_persist_time:
                wrong = True
        else:
            self._wrongway_since = None

        nav_detected = NAV_NONE
        if wrong:
            nav_detected = NAV_WRONG_WAY
        elif right:
            nav_detected = NAV_RIGHT
        elif straight:
            nav_detected = NAV_STRAIGHT

        if nav_detected != NAV_NONE:
            self._nav_state_hold = nav_detected
            self._nav_until = now + self.nav_hold_time

        nav_out = self._nav_state_hold if (now < self._nav_until) else NAV_NONE
        if now >= self._nav_until:
            self._nav_state_hold = NAV_NONE

        self.pub_nav.publish(Int8(nav_out))

        if self.display:
            vis = cv2.cvtColor(road_bin, cv2.COLOR_GRAY2BGR)
            cv2.line(vis, (0, int((hy0 + hy1) / 2)), (W - 1, int((hy0 + hy1) / 2)), (255, 255, 0), 1)
            cv2.line(vis, (0, int((cy0 + cy1) / 2)), (W - 1, int((cy0 + cy1) / 2)), (255, 0, 255), 1)
            cv2.line(vis, (0, int((ry0 + ry1) / 2)), (W - 1, int((ry0 + ry1) / 2)), (0, 255, 255), 1)
            cv2.line(vis, (0, int((py0 + py1) / 2)), (W - 1, int((py0 + py1) / 2)), (0, 128, 255), 1)

            vis[inter > 0] = (0, 255, 0)
            cv2.line(vis, (cx_img, 0), (cx_img, H - 1), (255, 0, 0), 1)

            ww_t = 0.0 if self._wrongway_since is None else (now - self._wrongway_since)
            txt = f"ex={ex:+.2f} found={int(found)} inter={inter_pix} danger={danger:.2f} fps={self.fps:.1f}"
            cv2.putText(vis, txt, (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

            txt2 = f"robot_near={int(robot_near)} cross_trig={int(trigger)} nav={int(nav_out)} ww_raw={int(wrong_raw)} ww_t={ww_t:.1f}"
            cv2.putText(vis, txt2, (2, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

            txt3 = f"park_seen={int(park_seen)} close={int(park_close)} pex={park_ex:+.2f} ptrig={int(park_trigger)}"
            cv2.putText(vis, txt3, (2, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

            cv2.imshow("road_bin+inter", vis)
            cv2.imshow("yolo_img", img)
            cv2.waitKey(1)


if __name__ == "__main__":
    rospy.init_node("detecteur_route_node")
    DetecteurRoute()
    rospy.spin()
