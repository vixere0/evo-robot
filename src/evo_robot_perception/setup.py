from setuptools import find_packages, setup

package_name = 'evo_robot_perception'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='bdullah_aran',
    maintainer_email='bdullah_aran@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'perception_state = evo_robot_perception.perception_state:main',
            'yolo_detector = evo_robot_perception.yolo_detector:main',
            'lidar_test = evo_robot_perception.lidar_test:main',
            'camera_test = evo_robot_perception.camera_test:main',
        ],
    },
)
