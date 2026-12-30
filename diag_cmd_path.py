#!/usr/bin/env python3
"""Bounded command-path diagnostic: publish TwistStamped on /cmd_vel, watch gz /cmd_vel and /odom."""
import subprocess, time, json, sys, os
import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock

out = {}
gzlog = open(sys.argv[1], "w")
gzp = subprocess.Popen(["gz", "topic", "-e", "-t", "/cmd_vel"], stdout=gzlog, stderr=subprocess.STDOUT)

rclpy.init()
n = rclpy.create_node("wp1_cmd_diag")
odom = []
clk = [None]
n.create_subscription(Odometry, "/odom", lambda m: odom.append((m.pose.pose.position.x, m.pose.pose.position.y, m.twist.twist.linear.x)), 50)
n.create_subscription(Clock, "/clock", lambda m: clk.__setitem__(0, m.clock.sec + m.clock.nanosec * 1e-9), 50)
pub = n.create_publisher(TwistStamped, "/cmd_vel", 10)

def spin_for(sec, v=None, w=0.0, stamped=True):
    end = time.monotonic() + sec
    nxt = 0
    while time.monotonic() < end:
        rclpy.spin_once(n, timeout_sec=0.02)
        if v is not None and time.monotonic() >= nxt:
            m = TwistStamped()
            if stamped and clk[0] is not None:
                m.header.stamp.sec = int(clk[0]); m.header.stamp.nanosec = int((clk[0] % 1) * 1e9)
            m.twist.linear.x = float(v); m.twist.angular.z = float(w)
            pub.publish(m)
            nxt = time.monotonic() + 0.1

spin_for(3.0)
out["subs_on_cmd_vel"] = [(e.node_name, e.topic_type) for e in n.get_subscriptions_info_by_topic("/cmd_vel")]
out["pubs_on_cmd_vel"] = [(e.node_name, e.topic_type) for e in n.get_publishers_info_by_topic("/cmd_vel")]
out["clock_start"] = clk[0]
x0 = odom[-1] if odom else None
spin_for(4.0, v=0.12, stamped=True)
x1 = odom[-1] if odom else None
out["after_stamped_cmd"] = {"odom_before": x0, "odom_after": x1, "max_abs_vx": max([abs(o[2]) for o in odom] or [0])}
spin_for(2.0, v=0.0)
x2 = odom[-1] if odom else None
spin_for(4.0, v=0.12, stamped=False)
x3 = odom[-1] if odom else None
out["after_zero_stamp_cmd"] = {"odom_before": x2, "odom_after": x3}
spin_for(1.5, v=0.0)
out["final_odom"] = odom[-1] if odom else None
out["clock_end"] = clk[0]
out["odom_count"] = len(odom)
gzp.terminate()
try: gzp.wait(timeout=3)
except Exception: gzp.kill()
gzlog.close()
print(json.dumps(out, indent=1))
n.destroy_node(); rclpy.shutdown()
