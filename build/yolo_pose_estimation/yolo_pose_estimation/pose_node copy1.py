#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from cv_bridge import CvBridge
import cv2
import numpy as np
from ultralytics import YOLO
import math

# ----------------- CONFIGURATION -----------------
PATH_POSE_MODEL = "yolov8s-pose"   # Modèle de pose pré-entraîné Ultralytics
PATH_DETECT_MODEL = "yolov8s"      # Modèle de détection d’objets pré-entraîné
VIDEO_IN = "/home/robonest/ros2_yolov8_ws/video1.mp4"
VIDEO_OUT = "/home/robonest/ros2_yolov8_ws/video_pose_output.mp4"

CONF_POSE = 0.2
CONF_TABLE = 0.25
ALLOWED_CLASSES = ["dining table"]
PROX_TOL = 30
W1 = 0.5  # Poids fallback distance
W2 = 0.5  # Poids fallback direction

# ----------------- UTILITAIRES -----------------
def safe_get(kps, idx):
    if idx < 0 or idx >= len(kps): return None
    x, y = kps[idx][:2]
    if np.isnan(x) or np.isnan(y): return None
    return (float(x), float(y))

def angle_between_vectors(v1, v2):
    if np.linalg.norm(v1) == 0 or np.linalg.norm(v2) == 0:
        return 180.0
    cosang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    cosang = np.clip(cosang, -1.0, 1.0)
    return math.degrees(math.acos(cosang))

def detect_posture(kps, bbox_h_prop):
    left_sh, right_sh = kps[5][:2], kps[6][:2]
    left_hip, right_hip = kps[11][:2], kps[12][:2]
    has_knees = all([not np.isnan(kps[i][0]) for i in [13, 14]])
    has_ankles = all([not np.isnan(kps[i][0]) for i in [15, 16]])
    shoulder_center = (left_sh + right_sh) / 2
    hip_center = (left_hip + right_hip) / 2
    if has_ankles:
        ankle_center = (kps[15][:2] + kps[16][:2]) / 2
        body_height = np.linalg.norm(shoulder_center - ankle_center)
        torso_height = np.linalg.norm(shoulder_center - hip_center)
        ratio = torso_height / body_height
    else:
        ratio = 1.0

    score_sitting = 0
    if has_knees and has_ankles:
        left_knee, right_knee = kps[13][:2], kps[14][:2]
        left_ankle, right_ankle = kps[15][:2], kps[16][:2]
        angle_left_knee = angle_between_vectors(left_hip - left_knee, left_ankle - left_knee)
        angle_right_knee = angle_between_vectors(right_hip - right_knee, right_ankle - right_knee)
        if (angle_left_knee + angle_right_knee)/2 < 120:
            score_sitting += 1
    if ratio > 0.65:
        score_sitting += 1
    return ("Sitting", (0, 0, 255)) if score_sitting >= 1 else ("Standing", (0, 255, 0))

def draw_skeleton(frame, kps, color):
    skeleton = [(5,6),(5,7),(7,9),(6,8),(8,10),(11,12),
                (5,11),(6,12),(11,13),(12,14),(13,15),(14,16)]
    for i,j in skeleton:
        if not np.isnan(kps[i][0]) and not np.isnan(kps[j][0]):
            cv2.line(frame, tuple(kps[i][:2].astype(int)), tuple(kps[j][:2].astype(int)), color, 2)
    for x,y in kps[:, :2]:
        if not np.isnan(x) and not np.isnan(y):
            cv2.circle(frame, (int(x), int(y)), 4, color, -1)

# ----------------- NODE ROS2 -----------------
class PoseNode(Node):
    def __init__(self):
        super().__init__("pose_node")
        self.bridge = CvBridge()
        self.pose_model = YOLO(PATH_POSE_MODEL)
        self.table_model = YOLO(PATH_DETECT_MODEL)
        self.cap = cv2.VideoCapture(VIDEO_IN)
        if not self.cap.isOpened():
            raise RuntimeError(f"Impossible d’ouvrir la vidéo {VIDEO_IN}")
        W = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        FPS = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.out = cv2.VideoWriter(VIDEO_OUT, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W,H))
        self.table_names = self.table_model.names
        self.timer = self.create_timer(1.0/FPS, self.process_video)

    def process_video(self):
        ret, frame = self.cap.read()
        if not ret:
            self.get_logger().info("🎬 Fin de la vidéo. Arrêt du node.")
            self.cleanup()
            return

        # --- Détection tables ---
        tables = []
        t_res_list = self.table_model.predict(source=frame, conf=CONF_TABLE, verbose=False)
        if len(t_res_list) > 0:
            r = t_res_list[0]
            if hasattr(r, "boxes") and r.boxes is not None:
                xyxy = r.boxes.xyxy.cpu().numpy()
                confs = r.boxes.conf.cpu().numpy()
                cls_idxs = r.boxes.cls.cpu().numpy()
                for i, box in enumerate(xyxy):
                    cls_name = self.table_names[int(cls_idxs[i])].lower()
                    if cls_name not in ALLOWED_CLASSES: continue
                    x1, y1, x2, y2 = map(float, box)
                    tables.append({
                        "id": f"T{len(tables)+1}",
                        "bbox": (x1, y1, x2, y2),
                        "center": ((x1+x2)/2, (y1+y2)/2)
                    })

        # Dessiner tables
        for t in tables:
            x1, y1, x2, y2 = map(int, map(round, t["bbox"]))
            cv2.rectangle(frame, (x1,y1), (x2,y2), (200,60,60), 2)
            cv2.putText(frame, t["id"], (x1, max(12,y1-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,60,60), 2)

        # --- Détection pose ---
        people = []
        p_res_list = self.pose_model.predict(source=frame, conf=CONF_POSE, verbose=False)
        if len(p_res_list) > 0:
            r = p_res_list[0]
            if hasattr(r, "keypoints") and r.keypoints is not None:
                kps_all = r.keypoints.xy.cpu().numpy()
                boxes = r.boxes.xyxy.cpu().numpy()
                confs = r.boxes.conf.cpu().numpy()
                for i in range(len(boxes)):
                    people.append({
                        "bbox": tuple(map(float, boxes[i])),
                        "kps": kps_all[i]
                    })

        # --- Associer personne-table ---
        for pid, person in enumerate(people, start=1):
            bbox = person["bbox"]
            kps = person["kps"]
            posture, color = detect_posture(kps, (bbox[3]-bbox[1])/frame.shape[0])
            assigned_table = None

            # Simple association par proximité
            if posture=="Sitting":
                bottom_kps = [safe_get(kps,i) for i in [11,12,13,14,15,16]]
                for t in tables:
                    x1, y1, x2, y2 = t["bbox"]
                    for kp in bottom_kps:
                        if kp is None: continue
                        if x1-PROX_TOL <= kp[0] <= x2+PROX_TOL and y1-PROX_TOL <= kp[1] <= y2+PROX_TOL:
                            assigned_table = t["id"]
                            break
                    if assigned_table: break

            # --- Dessiner personne + skeleton ---
            x1, y1, x2, y2 = map(int, map(round, bbox))
            cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
            draw_skeleton(frame, kps, color)
            txt = f"P{pid}:{posture}"
            if assigned_table:
                txt += f" -> {assigned_table}"
            else:
                txt += " -> None"
            cv2.putText(frame, txt, (x1,max(12,y1-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # --- Affichage + sortie vidéo ---
        self.out.write(frame)
        cv2.imshow("Pose Estimation", frame)
        if cv2.waitKey(1) & 0xFF==27:  # ESC pour quitter
            self.cleanup()

    def cleanup(self):
        self.timer.cancel()
        self.cap.release()
        self.out.release()
        cv2.destroyAllWindows()
        self.destroy_node()
        rclpy.shutdown()

# ----------------- MAIN -----------------
def main():
    rclpy.init()
    node = PoseNode()
    rclpy.spin(node)

if __name__=="__main__":
    main()
