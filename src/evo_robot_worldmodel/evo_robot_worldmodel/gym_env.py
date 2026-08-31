import gymnasium as gym
from gymnasium import spaces
import numpy as np
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
import time
import math
import subprocess

class EvoRobotEnv(gym.Env):
    def __init__(self, goal=(3.0, 0.0)):
        super().__init__()
        self.goal = np.array(goal, dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(8,), dtype=np.float32)

        if not rclpy.ok():
            rclpy.init(args=None)
        self.node = Node('gym_env_node')
        self.cmd_pub = self.node.create_publisher(Twist, '/cmd_vel', 10)
        self.latest_odom = None
        self.odom_sub = self.node.create_subscription(
            Odometry, '/model/evo_robot/odometry', self._odom_cb, 10
        )
        self.step_count = 0
        self.max_steps = 200
        self.origin_offset = np.array([0.0, 0.0], dtype=np.float32)

    def _odom_cb(self, msg):
        self.latest_odom = msg

    def _spin_until_odom(self, timeout=1.0):
        start = time.time()
        while self.latest_odom is None and time.time() - start < timeout:
            rclpy.spin_once(self.node, timeout_sec=0.05)

    def _get_obs(self):
        self._spin_until_odom()
        o = self.latest_odom
        x = o.pose.pose.position.x - self.origin_offset[0]
        y = o.pose.pose.position.y - self.origin_offset[1]
        yaw_z = o.pose.pose.orientation.z
        yaw_w = o.pose.pose.orientation.w
        lin_vel = o.twist.twist.linear.x
        ang_vel = o.twist.twist.angular.z
        dx = self.goal[0] - x
        dy = self.goal[1] - y
        return np.array([x, y, yaw_z, yaw_w, lin_vel, ang_vel, dx, dy], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        stop = Twist()
        self.cmd_pub.publish(stop)

        subprocess.run([
            'ign', 'service', '-s', '/world/empty/set_pose',
            '--reqtype', 'ignition.msgs.Pose',
            '--reptype', 'ignition.msgs.Boolean',
            '--timeout', '1000',
            '--req', 'name: "evo_robot" position: {x: 0.0, y: 0.0, z: 0.5} orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}'
        ], capture_output=True)

        time.sleep(0.3)
        self.latest_odom = None
        self._spin_until_odom()
        self.origin_offset = np.array([
            self.latest_odom.pose.pose.position.x,
            self.latest_odom.pose.pose.position.y
        ], dtype=np.float32)

        self.step_count = 0
        obs = self._get_obs()
        return obs, {}

    def step(self, action):
        twist = Twist()
        twist.linear.x = float(np.clip(action[0], -1, 1)) * 0.5
        twist.angular.z = float(np.clip(action[1], -1, 1)) * 1.0
        self.cmd_pub.publish(twist)
        for _ in range(5):
            rclpy.spin_once(self.node, timeout_sec=0.02)
        obs = self._get_obs()
        dist = math.sqrt(obs[6]**2 + obs[7]**2)
        reward = -dist * 0.1
        self.step_count += 1
        terminated = dist < 0.3
        if terminated:
            reward += 50.0
        truncated = self.step_count >= self.max_steps
        return obs, reward, terminated, truncated, {}

    def close(self):
        self.node.destroy_node()
        rclpy.shutdown()
