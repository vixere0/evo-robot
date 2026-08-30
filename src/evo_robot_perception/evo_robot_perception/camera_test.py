import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import os

class CameraTest(Node):
    def __init__(self):
        super().__init__('camera_test')
        self.bridge = CvBridge()
        self.subscription = self.create_subscription(
            Image, '/camera', self.callback, 10
        )
        self.save_path = os.path.expanduser('~/evo_robot_ws/camera_test.png')
        self.saved = False
        self.get_logger().info('Camera test node started, waiting for image...')

    def callback(self, msg):
        if self.saved:
            return
        cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        cv2.imwrite(self.save_path, cv_image)
        self.get_logger().info(f'Image saved to {self.save_path}, shape: {cv_image.shape}')
        self.saved = True

def main(args=None):
    rclpy.init(args=args)
    node = CameraTest()
    while rclpy.ok() and not node.saved:
        rclpy.spin_once(node)
    node.get_logger().info('Done, shutting down.')
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
