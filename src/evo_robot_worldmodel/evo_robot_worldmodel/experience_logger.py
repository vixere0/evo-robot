import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
import json
import os
import time

class ExperienceLogger(Node):
    def __init__(self):
        super().__init__('experience_logger')
        self.odom_sub = self.create_subscription(
            Odometry, '/model/evo_robot/odometry', self.odom_callback, 10
        )
        self.cmd_sub = self.create_subscription(
            Twist, '/cmd_vel', self.cmd_callback, 10
        )
        self.last_cmd = {'linear_x': 0.0, 'angular_z': 0.0}
        self.log_path = os.path.expanduser('~/evo_robot_ws/experience_log.jsonl')
        self.log_file = open(self.log_path, 'a')
        self.count = 0
        self.get_logger().info(f'Logging experience to {self.log_path}')

    def cmd_callback(self, msg):
        self.last_cmd = {'linear_x': msg.linear.x, 'angular_z': msg.angular.z}

    def odom_callback(self, msg):
        entry = {
            'time': time.time(),
            'state': {
                'x': msg.pose.pose.position.x,
                'y': msg.pose.pose.position.y,
                'yaw_z': msg.pose.pose.orientation.z,
                'yaw_w': msg.pose.pose.orientation.w,
                'lin_vel': msg.twist.twist.linear.x,
                'ang_vel': msg.twist.twist.angular.z,
            },
            'action': self.last_cmd,
        }
        self.log_file.write(json.dumps(entry) + '\n')
        self.count += 1
        if self.count % 100 == 0:
            self.log_file.flush()
            self.get_logger().info(f'Logged {self.count} entries')

def main(args=None):
    rclpy.init(args=args)
    node = ExperienceLogger()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.log_file.close()
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
