#!/usr/bin/env python3
"""Deterministic scripted motion for the WP1 recording pipeline.

Publishes geometry_msgs/TwistStamped on /cmd_vel (the type the ros_gz_bridge
configuration expects in this workspace) at 20 Hz, timed by simulation time.

Profile (simulation seconds):
  0-5    initial stationary rest (zero command)
  5-13   forward 0.12 m/s
  13-17  gentle left arc  0.12 m/s, +0.35 rad/s
  17-23  forward 0.12 m/s
  23-27  gentle right arc 0.12 m/s, -0.35 rad/s
  27-35  forward 0.12 m/s
  35-39  final stationary rest (zero command)
Set-point changes are ramped linearly over 0.5 s to keep accelerations small.
A tilt guard (ground-truth |roll| or |pitch| above 10 deg) or a stale clock aborts
the run and commands zero velocity.
"""
import argparse, json, math, sys, time
import rclpy
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import TwistStamped
from rosgraph_msgs.msg import Clock
from tf2_msgs.msg import TFMessage

PROFILE = [  # (name, duration_s, v_target, w_target)
    ("initial_rest", 5.0, 0.0, 0.0),
    ("forward_1", 8.0, 0.12, 0.0),
    ("left_arc", 4.0, 0.12, 0.35),
    ("forward_2", 6.0, 0.12, 0.0),
    ("right_arc", 4.0, 0.12, -0.35),
    ("forward_3", 8.0, 0.12, 0.0),
    ("final_rest", 4.0, 0.0, 0.0),
]
RAMP = 0.5
RATE_HZ = 20.0
TILT_LIMIT_DEG = 10.0


def rpy(q):
    sinr = 2.0 * (q.w * q.x + q.y * q.z)
    cosr = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
    roll = math.atan2(sinr, cosr)
    sinp = max(-1.0, min(1.0, 2.0 * (q.w * q.y - q.z * q.x)))
    return roll, math.asin(sinp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True, help="JSONL timeline output")
    ap.add_argument("--result", required=True, help="JSON result output")
    args = ap.parse_args()

    rclpy.init()
    n = rclpy.create_node("wp1_motion_commander")
    clock = {"t": None, "wall": 0.0}
    tilt = {"roll": 0.0, "pitch": 0.0, "max_roll": 0.0, "max_pitch": 0.0}

    def on_clock(m):
        clock["t"] = m.clock.sec + m.clock.nanosec * 1e-9
        clock["wall"] = time.monotonic()

    def on_gt(m):
        for tr in m.transforms:
            if tr.child_frame_id.lstrip("/") == "burger":
                r, p = rpy(tr.transform.rotation)
                tilt["roll"], tilt["pitch"] = math.degrees(r), math.degrees(p)
                tilt["max_roll"] = max(tilt["max_roll"], abs(tilt["roll"]))
                tilt["max_pitch"] = max(tilt["max_pitch"], abs(tilt["pitch"]))

    n.create_subscription(Clock, "/clock", on_clock, 50)
    n.create_subscription(TFMessage, "/ground_truth/pose", on_gt, qos_profile_sensor_data)
    pub = n.create_publisher(TwistStamped, "/cmd_vel", 10)
    log = open(args.log, "w")
    timeline = []

    def event(kind, **kw):
        d = {"event": kind, "simulation_s": clock["t"], "wall_unix_s": time.time(), **kw}
        timeline.append(d)
        log.write(json.dumps(d) + "\n")
        log.flush()

    def send(v, w):
        m = TwistStamped()
        if clock["t"] is not None:
            m.header.stamp.sec = int(clock["t"])
            m.header.stamp.nanosec = int(round((clock["t"] % 1.0) * 1e9))
            if m.header.stamp.nanosec >= 1000000000:
                m.header.stamp.sec += 1
                m.header.stamp.nanosec -= 1000000000
        m.header.frame_id = "base_link"
        m.twist.linear.x = float(v)
        m.twist.angular.z = float(w)
        pub.publish(m)

    period = 1.0 / RATE_HZ
    next_pub = [0.0]

    def spin_once():
        # Always block for the full period so incoming /clock messages cannot make the loop spin faster.
        rclpy.spin_once(n, timeout_sec=period)
        end = next_pub[0]
        while time.monotonic() < end:
            rclpy.spin_once(n, timeout_sec=max(0.0, end - time.monotonic()))

    def mark_published():
        next_pub[0] = time.monotonic() + period

    reason = "not-started"
    try:
        t_wait = time.monotonic()
        while clock["t"] is None:
            spin_once()
            if time.monotonic() - t_wait > 30:
                raise RuntimeError("no /clock within 30 s")
        # wait until the bridge is the subscriber and discovery has settled
        t_wait = time.monotonic()
        while n.count_subscribers("/cmd_vel") < 1:
            spin_once()
            if time.monotonic() - t_wait > 20:
                raise RuntimeError("no /cmd_vel subscriber (bridge) within 20 s")
        subs = [e.node_name for e in n.get_subscriptions_info_by_topic("/cmd_vel")]
        event("start", cmd_vel_subscribers=subs)
        v_cur = w_cur = 0.0
        for name, dur, v_t, w_t in PROFILE:
            t0 = clock["t"]
            v0, w0 = v_cur, w_cur
            event("phase-start", phase=name, duration_sim_s=dur, v_mps=v_t, w_radps=w_t)
            while clock["t"] - t0 < dur:
                spin_once()
                if time.monotonic() - clock["wall"] > 3.0:
                    raise RuntimeError("stale /clock")
                if max(abs(tilt["roll"]), abs(tilt["pitch"])) > TILT_LIMIT_DEG:
                    raise RuntimeError(f"tilt guard: roll {tilt['roll']:.2f} pitch {tilt['pitch']:.2f} deg")
                el = clock["t"] - t0
                a = min(1.0, el / RAMP) if RAMP > 0 else 1.0
                v_cur = v0 + a * (v_t - v0)
                w_cur = w0 + a * (w_t - w0)
                send(v_cur, w_cur)
                mark_published()
            v_cur, w_cur = v_t, w_t
            event("phase-end", phase=name, elapsed_sim_s=clock["t"] - t0)
        for _ in range(20):
            send(0.0, 0.0)
            mark_published()
            spin_once()
        reason = "completed-all-phases"
    except BaseException as e:  # noqa
        reason = f"{type(e).__name__}: {e}"
        event("abort", reason=reason)
    finally:
        try:
            end = time.monotonic() + 1.5
            while time.monotonic() < end:
                send(0.0, 0.0)
                mark_published()
                spin_once()
        except BaseException:
            pass
        event("zero-command-finalized", reason=reason)
        res = {"reason": reason, "profile": PROFILE, "ramp_s": RAMP, "rate_hz": RATE_HZ,
               "max_abs_roll_deg_live": tilt["max_roll"], "max_abs_pitch_deg_live": tilt["max_pitch"],
               "events": timeline}
        with open(args.result, "w") as f:
            json.dump(res, f, indent=1)
        log.close()
        n.destroy_node()
        rclpy.shutdown()
    print(json.dumps({"reason": reason, "max_abs_roll_deg_live": tilt["max_roll"],
                      "max_abs_pitch_deg_live": tilt["max_pitch"]}))
    sys.exit(0 if reason == "completed-all-phases" else 2)


if __name__ == "__main__":
    main()
