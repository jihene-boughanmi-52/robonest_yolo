#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from ultralytics import YOLO
import cv2
import time
import os

class CameraDetectionNode(Node):
    def __init__(self):
        super().__init__('camera_detection_node')

        # Load YOLOv11n FP16 ONNX model
        self.model = YOLO(
            "/home/robonest/ros2_yolov8_ws/src/yolo_object_detection/yolo_object_detection/yolo11n_simplified_fp16.onnx"
        )

        # CV Bridge
        self.bridge = CvBridge()

        # Subscribe to Astra color camera topic
        self.subscription = self.create_subscription(
            Image,
            "/camera/color/image_raw",
            self.image_callback,
            10
        )

        # Publisher for annotated frames
        self.annotated_pub = self.create_publisher(
            Image,
            "/camera/annotated_image",
            10
        )

        # Variables pour FPS moyen
        self.start_time = time.time()
        self.frame_count = 0

        # Video writer
        self.video_writer = None
        self.output_path = "/home/robonest/ros2_yolov8_ws/video_output.avi"

        self.get_logger().info("Camera detection node started.")

    def image_callback(self, msg):
        try:
            # Convert ROS2 Image to OpenCV
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f"CV Bridge error: {e}")
            return

        # Calcul du FPS de la frame précédente
        current_time = time.time()
        self.last_time = getattr(self, 'last_time', current_time)
        frame_fps = 1.0 / (current_time - self.last_time)
        self.last_time = current_time

        # Run YOLOv11n inference
        results = self.model(frame, verbose=False)
        annotated_frame = results[0].plot()

        # VideoWriter initialization
        if self.video_writer is None:
            height, width, _ = annotated_frame.shape
            self.video_writer = cv2.VideoWriter(
                self.output_path,
                cv2.VideoWriter_fourcc(*'XVID'),
                20,
                (width, height)
            )

        # Write frame to video
        self.video_writer.write(annotated_frame)

        # FPS moyenne
        self.frame_count += 1
        elapsed_time = time.time() - self.start_time
        avg_fps = self.frame_count / elapsed_time

        # Log FPS
        self.get_logger().info(f"Average FPS: {avg_fps:.2f} | Current FPS: {frame_fps:.2f}")

        # Publish annotated frame
        annotated_msg = self.bridge.cv2_to_imgmsg(annotated_frame, encoding="bgr8")
        self.annotated_pub.publish(annotated_msg)

    def destroy_node(self):
        # Fermer le writer vidéo
        if self.video_writer is not None:
            self.video_writer.release()
        super().destroy_node()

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

