#!/usr/bin/env python3
"""Simple ROS1 node to drive robot backwards by publishing to /cmd_vel.
Usage: python go_back_ros1.py --speed 0.2 --duration 2.0
"""
import argparse
import rospy
from geometry_msgs.msg import Twist


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--speed', type=float, default=0.2, help='Backward speed (m/s)')
    parser.add_argument('--duration', type=float, default=2.0, help='Duration in seconds')
    args = parser.parse_args()

    rospy.init_node('go_back')
    pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)
    rate = rospy.Rate(10)

    twist = Twist()
    twist.linear.x = -abs(args.speed)

    start = rospy.Time.now()
    rospy.loginfo(f"Driving backwards at {twist.linear.x} m/s for {args.duration} s")
    try:
        while not rospy.is_shutdown() and (rospy.Time.now() - start).to_sec() < args.duration:
            pub.publish(twist)
            rate.sleep()
    except rospy.ROSInterruptException:
        pass

    # stop
    twist.linear.x = 0.0
    pub.publish(twist)
    rospy.loginfo('Stopped')


if __name__ == '__main__':
    main()
