#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import cv2
from ultralytics import YOLO

class VideoDetectionNode(Node):
    def __init__(self):
        super().__init__("video_detection_node")
        self.video_path = "/home/robonest/ros2_yolov8_ws/video1.mp4"
        self.model = YOLO("yolov8s.pt")
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            self.get_logger().error(f"Impossible d'ouvrir la vidéo {self.video_path}")
            exit(1)
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.timer = self.create_timer(1.0/fps, self.process_frame)

    def process_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            self.cleanup()
            return
        results = self.model(frame, verbose=False)
        annotated_frame = results[0].plot()
        cv2.imshow("YOLOv8 Video Detection", annotated_frame)
        if cv2.waitKey(1) & 0xFF == 27:
            self.cleanup()

    def cleanup(self):
        self.timer.cancel()
        self.cap.release()
        cv2.destroyAllWindows()
        self.destroy_node()
        rclpy.shutdown()

def main():
    rclpy.init()
    node = VideoDetectionNode()
    rclpy.spin(node)

if __name__ == "__main__":
    main()
