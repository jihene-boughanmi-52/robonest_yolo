import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/jihenrobonest/ros2_yolov8_ws/install/yolo_object_detection'
