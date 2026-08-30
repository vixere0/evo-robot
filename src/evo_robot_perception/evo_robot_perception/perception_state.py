import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge
from ultralytics import YOLO
import json

class PerceptionState(Node):
    def __init__(self):
        super().__init__('perception_state')
        self.bridge = CvBridge()
        self.model = YOLO('yolov8n.pt')
        self.subscription = self.create_subscription(
            Image, '/camera', self.callback, 10
        )
        self.state_pub = self.create_publisher(String, '/perception/state', 10)
        self.get_logger().info('Perception state node started.')
        self.frame_count = 0

    def callback(self, msg):
        cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        img_width = cv_image.shape[1]
        results = self.model(cv_image, verbose=False)
        self.frame_count += 1

        objects = []
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            cls_name = self.model.names[cls_id]
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            box_center_x = (x1 + x2) / 2
            box_width = x2 - x1

            # Ekranda nerede: sol / orta / sağ
            if box_center_x < img_width * 0.33:
                position = 'left'
            elif box_center_x > img_width * 0.66:
                position = 'right'
            else:
                position = 'center'

            # Bounding box genişliğine göre kaba yakınlık tahmini
            proximity = 'close' if box_width > img_width * 0.3 else 'far'

            objects.append({
                'class': cls_name,
                'confidence': round(conf, 2),
                'position': position,
                'proximity': proximity
            })

        state_msg = String()
        state_msg.data = json.dumps({'frame': self.frame_count, 'objects': objects})
        self.state_pub.publish(state_msg)

        if objects and self.frame_count % 10 == 0:
            self.get_logger().info(f'State: {state_msg.data}')

def main(args=None):
    rclpy.init(args=args)
    node = PerceptionState()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
