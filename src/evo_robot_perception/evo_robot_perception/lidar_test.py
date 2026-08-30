import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan

class LidarTest(Node):
    def __init__(self):
        super().__init__('lidar_test')
        self.subscription = self.create_subscription(
            LaserScan, '/scan', self.callback, 10
        )
        self.done = False
        self.get_logger().info('Lidar test node started, waiting for scan...')

    def callback(self, msg):
        if self.done:
            return
        ranges = msg.ranges
        valid = [r for r in ranges if r == r and r != float('inf')]  # nan/inf filtrele
        self.get_logger().info(f'Total points: {len(ranges)}')
        self.get_logger().info(f'Valid (finite) points: {len(valid)}')
        if valid:
            self.get_logger().info(f'Min distance: {min(valid):.2f}m, Max distance: {max(valid):.2f}m')
        else:
            self.get_logger().info('All points are inf/nan (no obstacles in range, expected in empty world)')
        self.done = True

def main(args=None):
    rclpy.init(args=args)
    node = LidarTest()
    while rclpy.ok() and not node.done:
        rclpy.spin_once(node)
    node.get_logger().info('Done, shutting down.')
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
