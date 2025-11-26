from setuptools import setup

package_name = 'yolo_pose_estimation'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    install_requires=['setuptools', 'ultralytics', 'opencv-python', 'numpy'],
    zip_safe=True,
    maintainer='jihenrobonest',
    maintainer_email='jihenrobonest@example.com',
    description='ROS2 package for pose estimation using YOLOv8',
    license='Apache License 2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'pose_node = yolo_pose_estimation.pose_node:main',
        ],
    },
)

