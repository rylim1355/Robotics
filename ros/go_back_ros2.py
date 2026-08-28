#!/usr/bin/env python3
"""Simple ROS2 node to drive robot backwards by publishing to /cmd_vel.
Usage: python go_back_ros2.py --speed 0.2 --duration 2.0
"""
import argparse
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist


class GoBackNode(Node):
    def __init__(self, speed, duration):
        super().__init__('go_back')
        self.pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.speed = -abs(speed)
        self.duration = duration
        self.timer = self.create_timer(0.1, self._on_timer)
        self.start = self.get_clock().now()

    def _on_timer(self):
        elapsed = (self.get_clock().now() - self.start).nanoseconds / 1e9
        twist = Twist()
        if elapsed < self.duration:
            twist.linear.x = self.speed
            self.pub.publish(twist)
        else:
            twist.linear.x = 0.0
            self.pub.publish(twist)
            rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--speed', type=float, default=0.2, help='Backward speed (m/s)')
    parser.add_argument('--duration', type=float, default=2.0, help='Duration in seconds')
    args = parser.parse_args()

    rclpy.init()
    node = GoBackNode(args.speed, args.duration)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
