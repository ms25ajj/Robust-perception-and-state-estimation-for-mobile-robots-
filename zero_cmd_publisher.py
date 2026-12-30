#!/usr/bin/env python3
"""Publish zero TwistStamped on /cmd_vel at 10 Hz until terminated (creates /cmd_vel before recording)."""
import rclpy
from geometry_msgs.msg import TwistStamped
from rosgraph_msgs.msg import Clock
rclpy.init()
n = rclpy.create_node("wp1_zero_cmd_publisher")
pub = n.create_publisher(TwistStamped, "/cmd_vel", 10)
clock = {"msg": None}
n.create_subscription(Clock, "/clock", lambda m: clock.__setitem__("msg", m.clock), 10)
def tick():
    if clock["msg"] is None:
        return
    m = TwistStamped()
    m.header.stamp = clock["msg"]
    m.header.frame_id = "base_link"
    pub.publish(m)
n.create_timer(0.1, tick)
try:
    rclpy.spin(n)
except BaseException:
    pass
