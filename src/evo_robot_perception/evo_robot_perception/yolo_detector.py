import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from ultralytics import YOLO

class YoloDetector(Node):
    def __init__(self):
        super().__init__('yolo_detector')
        self.bridge = CvBridge()
        self.model = YOLO('yolov8n.pt')
        self.subscription = self.create_subscription(
            Image, '/camera', self.callback, 10
        )
        self.get_logger().info('YOLO detector started, waiting for images...')
        self.frame_count = 0

    def callback(self, msg):
        cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        results = self.model(cv_image, verbose=False)
        self.frame_count += 1

        detections = results[0].boxes
        if len(detections) > 0:
            for box in detections:
                cls_id = int(box.cls[0])
                cls_name = self.model.names[cls_id]
                conf = float(box.conf[0])
                self.get_logger().info(f'Frame {self.frame_count}: Detected {cls_name} ({conf:.2f})')
        else:
            if self.frame_count % 30 == 0:
                self.get_logger().info(f'Frame {self.frame_count}: No detections (expected in empty world)')

def main(args=None):
    rclpy.init(args=args)
    node = YoloDetector()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
