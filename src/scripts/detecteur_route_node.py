#!/usr/bin/env python3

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

        # ---------------- Params ----------------
        self.target_size = int(rospy.get_param("~target_size", 128))
        self.conf_threshold = float(rospy.get_param("~conf_threshold", 0.25))
        self.display = bool(rospy.get_param("~display", False))
        self.log_period = float(rospy.get_param("~log_period", 0.5))

        # Route
        self.roi_y0 = float(rospy.get_param("~roi_y0", 0.60))
        self.hline_y = float(rospy.get_param("~hline_y", 0.55))
        self.hline_thickness = int(rospy.get_param("~hline_thickness", 3))
        self.min_intersection_pix = int(rospy.get_param("~min_intersection_pix", 15))

        # Crosswalk
        self.crosswalk_conf_min = float(rospy.get_param("~crosswalk_conf_min", 0.45))
        self.cross_hline_y = float(rospy.get_param("~cross_hline_y", 0.93))
        self.cross_hline_thickness = int(rospy.get_param("~cross_hline_thickness", 6))
        self.cross_min_intersection_pix = int(rospy.get_param("~cross_min_intersection_pix", 30))
        self.crosswalk_cooldown = float(rospy.get_param("~crosswalk_cooldown", 5.0))
        self._cross_prev_seen = False
        self._cross_cooldown_until = 0.0

        # Robot near
        self.robot_conf_min = float(rospy.get_param("~robot_conf_min", 0.45))
        self.robot_hline_y = float(rospy.get_param("~robot_hline_y", 0.50))
        self.robot_hline_thickness = int(rospy.get_param("~robot_hline_thickness", 6))
        self.robot_min_intersection_pix = int(rospy.get_param("~robot_min_intersection_pix", 30))

        # ---------------- Parking detection ----------------
        self.parking_conf_min = float(rospy.get_param("~parking_conf_min", 0.45))
        self.parking_right_margin = float(rospy.get_param("~parking_right_margin", 0.10))

        # parking_area_min : seuil minimal pour considerer le masque valide
        self.parking_area_min = float(rospy.get_param("~parking_area_min", 0.010))

        # Normalisation de la distance :
        #   park_area brute est en [parking_area_min .. parking_area_max]
        #   on la remap en [0..1] puis distance = 1 - area_norm
        #   => distance=1 quand on vient de le voir, distance=0 quand on est dessus
        self.parking_area_max = float(rospy.get_param("~parking_area_max", 0.40))

        # Nav
        self.nav_conf_min = float(rospy.get_param("~nav_conf_min", 0.40))
        self.nav_hold_time = float(rospy.get_param("~nav_hold_time", 1.0))
        self._nav_until = 0.0
        self._nav_state_hold = NAV_NONE

        # Wrong way persistence (detector side)
        self.wrongway_persist_time = float(rospy.get_param("~wrongway_persist_time", 2.5))
        self._wrongway_since = None

        # ---------------- Model ----------------
        self.model_path = rospy.get_param(
            "~model_path",
            "/home/ubuntu/catkin_ws/src/roadtracking/src/scripts/best.onnx"
        )
        rospy.loginfo("Loading YOLO SEG: %s", self.model_path)
        self.model = YOLO(self.model_path, task="segment")
        rospy.loginfo("Model loaded")

        # ---------------- Classes ----------------
        # 0 Road
        # 1 Tree
        # 2 arrow_right
        # 3 arrow_right_reverse
        # 4 arrow_straight_right
        # 5 arrow_straight_right_reverse
        # 6 crosswalk
        # 7 line_yellow
        # 8 parking
        # 9 robot
        # 10 traffic_light
        self.NC = 11
        self.ROUTE_ID = 0
        self.ARROW_RIGHT_ID = 2
        self.ARROW_RIGHT_INV_ID = 3
        self.ARROW_STRAIGHT_RIGHT_ID = 4
        self.ARROW_STRAIGHT_RIGHT_INV_ID = 5
        self.CROSSWALK_ID = 6
        self.PARKING_ID = 8
        self.ROBOT_ID = 9
        self.TRAFFIC_LIGHT_ID = 10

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

        # ---------------- ROS I/O ----------------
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

        # Parking outputs :
        #   /parking_error  ->  Vector3(park_ex, park_distance, seen)
        #                        park_ex       : -1..+1  (centre du masque parking, relatif au centre image)
        #                        park_distance : 0..1    (0 = tres proche / dessus, 1 = loin)
        #                        seen          : 0 ou 1
        self.pub_parking_err = rospy.Publisher("/parking_error", Vector3, queue_size=10)
        # /parking_right : True quand le parking est a droite
        self.pub_parking_right = rospy.Publisher("/parking_right", Bool, queue_size=10)

        # ---------------- Perf/log ----------------
        self.last_time = time.time()
        self.fps = 0.0
        self._last_log = time.time()

        rospy.loginfo("DetecteurRoute ready")

    # ---------------- Helpers ----------------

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

    @staticmethod
    def make_hline(H, W, y_frac, thickness):
        y_line = int(np.clip(y_frac, 0.0, 1.0) * H)
        y0 = max(0, y_line - thickness // 2)
        y1 = min(H, y0 + thickness)
        hline = np.zeros((H, W), dtype=np.uint8)
        hline[y0:y1, :] = 255
        return hline, y0, y1

    def area_to_distance(self, park_area):
        """
        Convertit park_area (fraction de l image occupee par le masque parking)
        en distance normalisee 0..1.

        Logique :
          - park_area petit  (loin)   -> distance proche de 1
          - park_area grand  (proche) -> distance proche de 0

        On remap [parking_area_min .. parking_area_max] -> [1 .. 0]
        En dehors de ces bornes on clamp.
        """
        a_min = self.parking_area_min   # ex 0.01  -> distance = 1.0
        a_max = self.parking_area_max   # ex 0.40  -> distance = 0.0
        if a_max <= a_min:
            return 1.0
        # remap lineaire puis inversion
        t = (park_area - a_min) / (a_max - a_min)   # 0 a 1 quand area monte
        distance = 1.0 - t                           # 1 a 0
        return float(np.clip(distance, 0.0, 1.0))

    # ---------------- Publier par defaut (rien detecte) ----------------

    def safe_publish_defaults(self):
        self.pub_err.publish(Vector3(0.0, 0.0, 0.0))
        self.pub_cross.publish(Bool(False))
        self.pub_nav.publish(Int8(NAV_NONE))
        self.pub_present.publish(Int8MultiArray(data=[0] * self.NC))
        self.pub_maxconf.publish(Float32MultiArray(data=[0.0] * self.NC))
        self.pub_robot_near.publish(Bool(False))
        self.pub_parking_err.publish(Vector3(0.0, 1.0, 0.0))   # distance=1 (loin), seen=0
        self.pub_parking_right.publish(Bool(False))
        self._wrongway_since = None

    # ---------------- Callback principale ----------------

    def camera_callback(self, msg):
        try:
            self.detect(msg)
        except Exception as e:
            rospy.logerr_throttle(1.0, "detect() crash: %s", str(e))
            self.safe_publish_defaults()

    def detect(self, msg):
        now = time.time()
        dt = now - self.last_time
        if dt > 0.0:
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt)
        self.last_time = now

        frame = self.bridge.compressed_imgmsg_to_cv2(msg, "bgr8")
        img = self.preprocess(frame)

        results = self.model.predict(img, imgsz=self.target_size, conf=self.conf_threshold, verbose=False)
        res = results[0]

        H, W = img.shape[:2]
        cx_img = W // 2

        if res.masks is None or res.boxes is None:
            self.log("YOLO: no masks | fps=%.1f", self.fps)
            self.safe_publish_defaults()
            return

        masks = res.masks.data.cpu().numpy()
        classes = res.boxes.cls.cpu().numpy().astype(int)
        confs = res.boxes.conf.cpu().numpy()

        # Presence arrays
        present = [0] * self.NC
        maxconf = [0.0] * self.NC
        for c, cf in zip(classes, confs):
            c = int(c)
            if 0 <= c < self.NC:
                present[c] = 1
                if float(cf) > maxconf[c]:
                    maxconf[c] = float(cf)

        self.pub_present.publish(Int8MultiArray(data=present))
        self.pub_maxconf.publish(Float32MultiArray(data=maxconf))

        cls_names = [self.ID2NAME.get(int(c), str(int(c))) for c in classes]
        self.log("YOLO: N=%d cls=%s fps=%.1f", len(classes), cls_names, self.fps)

        # ---------------- Route mask -> ex + danger ----------------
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

        # ex from horizon intersection
        ex = 0.0
        found = 0.0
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

        self.pub_err.publish(Vector3(ex, danger, found))

        # ---------------- Crosswalk oneshot + cooldown ----------------
        cross_seen_now = False
        cross_idx = np.where(classes == self.CROSSWALK_ID)[0]
        cross_hline, cy0, cy1 = self.make_hline(H, W, self.cross_hline_y, self.cross_hline_thickness)
        for i in cross_idx:
            if float(confs[i]) < self.crosswalk_conf_min:
                continue
            cross_bin = np.zeros((H, W), dtype=np.uint8)
            cross_bin[masks[i] > 0.5] = 255
            cinter = cv2.bitwise_and(cross_bin, cross_hline)
            if int(np.count_nonzero(cinter)) >= self.cross_min_intersection_pix:
                cross_seen_now = True
                break

        trigger = False
        if (not self._cross_prev_seen) and cross_seen_now and (now >= self._cross_cooldown_until):
            trigger = True
            self._cross_cooldown_until = now + self.crosswalk_cooldown

        self._cross_prev_seen = cross_seen_now
        self.pub_cross.publish(Bool(trigger))

        # ---------------- Robot near (stop) ----------------
        robot_near = False
        robot_idx = np.where(classes == self.ROBOT_ID)[0]
        robot_hline, ry0, ry1 = self.make_hline(H, W, self.robot_hline_y, self.robot_hline_thickness)
        for i in robot_idx:
            if float(confs[i]) < self.robot_conf_min:
                continue
            robot_bin = np.zeros((H, W), dtype=np.uint8)
            robot_bin[masks[i] > 0.5] = 255
            rinter = cv2.bitwise_and(robot_bin, robot_hline)
            if int(np.count_nonzero(rinter)) >= self.robot_min_intersection_pix:
                robot_near = True
                break
        self.pub_robot_near.publish(Bool(robot_near))

        # ---------------- Parking : ex + distance ----------------
        park_seen     = False
        park_ex       = 0.0
        park_distance = 1.0   # par defaut : loin
        park_right    = False

        parking_idx = np.where(classes == self.PARKING_ID)[0]
        if len(parking_idx) > 0:
            # on garde le plus grand masque parking
            areas = [np.sum(masks[i]) for i in parking_idx]
            i_best = int(parking_idx[int(np.argmax(areas))])

            if float(confs[i_best]) >= self.parking_conf_min:
                park_bin  = (masks[i_best] > 0.5).astype(np.uint8) * 255
                area_pix  = float(np.count_nonzero(park_bin))
                park_area = float(np.clip(area_pix / float(H * W), 0.0, 1.0))

                if park_area >= self.parking_area_min:
                    # --- centre horizontal (ex) ---
                    M = cv2.moments(park_bin)
                    if M["m00"] != 0:
                        Xp = int(M["m10"] / M["m00"])
                        park_ex = float((Xp - cx_img) / float(cx_img))
                        park_ex = float(np.clip(park_ex, -1.0, 1.0))

                    # --- distance normalisee (0=proche, 1=loin) ---
                    park_distance = self.area_to_distance(park_area)

                    park_seen  = True
                    park_right = (park_ex >= self.parking_right_margin)

        # Publication :  Vector3(park_ex, park_distance, seen)
        self.pub_parking_err.publish(
            Vector3(park_ex, park_distance, 1.0 if park_seen else 0.0)
        )
        self.pub_parking_right.publish(Bool(bool(park_seen and park_right)))

        # ---------------- Nav state (arrows) ----------------
        def any_cls_with_conf(cls_id, thr):
            idx = np.where(classes == cls_id)[0]
            for k in idx:
                if float(confs[k]) >= thr:
                    return True
            return False

        right    = any_cls_with_conf(self.ARROW_RIGHT_ID,                self.nav_conf_min)
        straight = any_cls_with_conf(self.ARROW_STRAIGHT_RIGHT_ID,       self.nav_conf_min)

        wrong_raw = (
            any_cls_with_conf(self.ARROW_RIGHT_INV_ID,            self.nav_conf_min) or
            any_cls_with_conf(self.ARROW_STRAIGHT_RIGHT_INV_ID,   self.nav_conf_min)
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

        # ---------------- Display ----------------
        if self.display:
            vis = cv2.cvtColor(road_bin, cv2.COLOR_GRAY2BGR)
            cv2.line(vis, (0, int((hy0 + hy1) / 2)), (W - 1, int((hy0 + hy1) / 2)), (255, 255, 0), 1)
            cv2.line(vis, (0, int((cy0 + cy1) / 2)), (W - 1, int((cy0 + cy1) / 2)), (255, 0, 255), 1)
            cv2.line(vis, (0, int((ry0 + ry1) / 2)), (W - 1, int((ry0 + ry1) / 2)), (0, 255, 255), 1)
            cv2.line(vis, (cx_img, 0), (cx_img, H - 1), (255, 0, 0), 1)

            txt = "ex=%.2f found=%d danger=%.2f fps=%.1f inter=%d" % (ex, int(found), danger, self.fps, inter_pix)
            cv2.putText(vis, txt, (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

            txt2 = "park_seen=%d park_ex=%.2f park_dist=%.2f park_right=%d" % (
                int(park_seen), park_ex, park_distance, int(park_right)
            )
            cv2.putText(vis, txt2, (2, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

            cv2.imshow("road_bin", vis)
            cv2.imshow("yolo_img", img)
            cv2.waitKey(1)


if __name__ == "__main__":
    rospy.init_node("detecteur_route_node", anonymous=False)
    DetecteurRoute()
    rospy.spin()