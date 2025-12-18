from setuptools import setup

package_name = 'yolo_object_detection'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    install_requires=[
        'setuptools',
        'numpy',
        'opencv-python',
        'onnxruntime'
    ],
    zip_safe=True,
    maintainer='Jihen Boughanmi',
    maintainer_email='boughanmijihen4@gmail.com',
    description='ROS2 package for YOLO ONNX object detection',
    license='Apache License 2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'video_node = yolo_object_detection.video_node:main',
            'video_node_copy = yolo_object_detection.video_node_copy:main',
        ],
    },
)

