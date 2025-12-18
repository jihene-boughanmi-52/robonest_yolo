#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge
from ultralytics import YOLO
import cv2
import numpy as np

class CameraDetectionNode(Node):
    def __init__(self):
        super().__init__("camera_detection_node")
       
        # ------------------------
        # 🔧 CLASSES AUTORISEES
        # ------------------------
        self.allowed_classes = ["person", "dining table", "chair"]
       
        # Charger le modèle YOLOv8
        self.model = YOLO("/home/robonest/ros2_yolov8_ws/yolov8n.pt")
       
        # CV Bridge pour conversion ROS2 <-> OpenCV
        self.bridge = CvBridge()
       
        # Subscription au topic de la caméra
        self.subscription = self.create_subscription(
            Image,
            "/camera/color/image_raw",
            self.image_callback,
            10
        )

        # Publisher pour les frames annotées
        self.annotated_pub = self.create_publisher(
            Image,
            "/camera/annotated_image",
            10
        )

        # Publisher pour les labels détectés
        self.counts_pub = self.create_publisher(
            String,
            "/yolo/object_labels",
            10
        )

        self.get_logger().info("Camera detection node started.")

    def image_callback(self, msg):
        try:
            # Conversion ROS2 Image -> OpenCV
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f"CV Bridge error: {e}")
            return

        # Inference YOLOv8
        results = self.model(frame, verbose=False)

        counts = {}
        annotated_frame = frame.copy()

        if results[0].boxes is not None and len(results[0].boxes) > 0:
            for box in results[0].boxes:
                cls_idx = int(box.cls.cpu().numpy())
                name = results[0].names[cls_idx]
                conf = float(box.conf.cpu().numpy())

                # Ne garder que les classes autorisées
                if name in self.allowed_classes:
                    counts[name] = counts.get(name, 0) + 1

                    # Dessiner la box et le label
                    xyxy = box.xyxy.cpu().numpy()[0]
                    x1, y1, x2, y2 = map(int, xyxy)
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(annotated_frame, f"{name} {conf:.2f}", (x1, y1-5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Publier le comptage sur ROS2
        msg_counts = String()
        msg_counts.data = str(counts)
        self.counts_pub.publish(msg_counts)

        # Afficher la frame annotée
        annotated_msg = self.bridge.cv2_to_imgmsg(annotated_frame, encoding="bgr8")
        self.annotated_pub.publish(annotated_msg)

        # Optionnel : log dans le terminal
        self.get_logger().info(f"Detected objects: {counts}")

def main():
    rclpy.init()
    node = CameraDetectionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()

