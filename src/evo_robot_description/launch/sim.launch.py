import os
from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node

def generate_launch_description():
    urdf_path = os.path.expanduser(
        '~/evo_robot_ws/src/evo_robot_description/urdf/evo_robot.urdf'
    )
    with open(urdf_path, 'r') as f:
        robot_description = f.read()

    return LaunchDescription([
        ExecuteProcess(
            cmd=['ign', 'gazebo', '-s', '-r', '-v', '4', 'empty.sdf'],
            output='screen'
        ),
        Node(
            package='ros_gz_sim',
            executable='create',
            arguments=['-file', urdf_path, '-name', 'evo_robot',
                       '-x', '0', '-y', '0', '-z', '0.5'],
            output='screen'
        ),
        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            arguments=[
                '/cmd_vel@geometry_msgs/msg/Twist@gz.msgs.Twist',
                '/model/evo_robot/odometry@nav_msgs/msg/Odometry@gz.msgs.Odometry',
                '/camera@sensor_msgs/msg/Image@gz.msgs.Image',
                '/scan@sensor_msgs/msg/LaserScan@gz.msgs.LaserScan',
                '/world/empty/dynamic_pose/info@geometry_msgs/msg/PoseArray@gz.msgs.Pose_V',
            ],
            output='screen'
        ),
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            parameters=[{'robot_description': robot_description}],
            output='screen'
        ),
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            arguments=['0', '0', '0', '0', '0', '0', 'world', 'evo_robot/odom'],
            output='screen'
        ),
    ])
