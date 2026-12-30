#!/usr/bin/env python3
"""Verify a WP1 recording for Milestone M1.

Usage: verify_bag.py <run_dir> <output_json>
<run_dir> contains bag/ (MCAP + metadata.yaml) and the runner logs.
Reads the bag with rosbag2_py, decodes with rclpy.serialization. Read-only.
"""
import hashlib, json, math, os, sys
import yaml
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

REQUIRED = ["/clock", "/tf", "/tf_static", "/odom", "/imu", "/scan", "/ground_truth/pose", "/cmd_vel"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rpy(x, y, z, w):
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def stamp(s):
    return s.sec + s.nanosec * 1e-9


def path_length(pts):
    return sum(math.hypot(b[1] - a[1], b[2] - a[2]) for a, b in zip(pts, pts[1:]))


def main():
    run_dir, out_json = sys.argv[1], sys.argv[2]
    bag_dir = os.path.join(run_dir, "bag")
    meta = yaml.safe_load(open(os.path.join(bag_dir, "metadata.yaml")))["rosbag2_bagfile_information"]
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag_dir, storage_id="mcap"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    counts = {k: 0 for k in types}
    clocks, odom, gt, imu, cmd = [], [], [], [], []
    tf_pairs, tf_static_pairs = {}, {}
    gt_names = set()
    log_times = []
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        counts[topic] += 1
        log_times.append(t_ns)
        m = deserialize_message(data, get_message(types[topic]))
        if topic == "/clock":
            clocks.append(stamp(m.clock))
        elif topic == "/odom":
            p = m.pose.pose
            r, pi, y = rpy(p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w)
            odom.append((stamp(m.header.stamp), p.position.x, p.position.y, y, m.twist.twist.linear.x,
                         m.twist.twist.angular.z, m.header.frame_id, m.child_frame_id))
        elif topic == "/ground_truth/pose":
            for tr in m.transforms:
                gt_names.add((tr.header.frame_id, tr.child_frame_id))
                if tr.child_frame_id.lstrip("/") == "burger":
                    t = tr.transform
                    r, pi, y = rpy(t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w)
                    gt.append((stamp(tr.header.stamp), t.translation.x, t.translation.y, t.translation.z, r, pi, y))
        elif topic == "/imu":
            q = m.orientation
            r, pi, y = rpy(q.x, q.y, q.z, q.w)
            imu.append((stamp(m.header.stamp), r, pi, y, m.angular_velocity.z, m.linear_acceleration.x,
                        m.linear_acceleration.y, m.linear_acceleration.z, m.header.frame_id))
        elif topic == "/cmd_vel":
            cmd.append((stamp(m.header.stamp), m.twist.linear.x, m.twist.angular.z))
        elif topic in ("/tf", "/tf_static"):
            d = tf_pairs if topic == "/tf" else tf_static_pairs
            for tr in m.transforms:
                k = f"{tr.header.frame_id} -> {tr.child_frame_id}"
                e = d.setdefault(k, {"count": 0, "translation": None, "rotation_xyzw": None})
                e["count"] += 1
                e["translation"] = [tr.transform.translation.x, tr.transform.translation.y, tr.transform.translation.z]
                e["rotation_xyzw"] = [tr.transform.rotation.x, tr.transform.rotation.y, tr.transform.rotation.z,
                                      tr.transform.rotation.w]

    res = {"run_dir": run_dir, "storage": meta.get("storage_identifier"),
           "metadata_duration_s": meta["duration"]["nanoseconds"] / 1e9,
           "metadata_message_count": meta["message_count"],
           "topic_types": types, "topic_counts": counts,
           "required_topics": {t: counts.get(t, 0) for t in REQUIRED}}
    res["all_required_topics_present"] = all(counts.get(t, 0) > 0 for t in REQUIRED)
    res["bag_log_time_span_s"] = (max(log_times) - min(log_times)) / 1e9 if log_times else None
    if clocks:
        res["clock"] = {"first_sim_s": clocks[0], "last_sim_s": clocks[-1], "span_s": clocks[-1] - clocks[0],
                        "monotonic": all(b >= a for a, b in zip(clocks, clocks[1:]))}

    # motion from ground truth and odometry (header stamps, sim time)
    def motion(series, label):
        if not series:
            return None
        pts = [(s[0], s[1], s[2]) for s in series]
        x0, y0 = pts[0][1], pts[0][2]
        x1, y1 = pts[-1][1], pts[-1][2]
        return {"first_stamp_s": pts[0][0], "last_stamp_s": pts[-1][0],
                "start_xy": [x0, y0], "end_xy": [x1, y1],
                "net_displacement_m": math.hypot(x1 - x0, y1 - y0),
                "path_length_m": path_length(pts),
                "x_span_m": max(p[1] for p in pts) - min(p[1] for p in pts),
                "y_span_m": max(p[2] for p in pts) - min(p[2] for p in pts)}
    res["ground_truth_frames_seen"] = sorted([list(x) for x in gt_names])
    res["ground_truth_motion"] = motion(gt, "gt")
    res["odometry_motion"] = motion(odom, "odom")
    if odom:
        res["odometry_frames"] = {"frame_id": odom[0][6], "child_frame_id": odom[0][7]}
    if gt:
        res["ground_truth_origin_note"] = {"first_gt_xyz": list(gt[0][1:4]), "first_odom_xy": list(odom[0][1:3]) if odom else None}

    # tilt
    if gt:
        res["ground_truth_tilt"] = {"max_abs_roll_deg": max(abs(math.degrees(s[4])) for s in gt),
                                    "max_abs_pitch_deg": max(abs(math.degrees(s[5])) for s in gt),
                                    "z_min_m": min(s[3] for s in gt), "z_max_m": max(s[3] for s in gt),
                                    "yaw_change_deg": math.degrees(gt[-1][6] - gt[0][6]),
                                    "samples": len(gt)}
    if imu:
        res["imu_tilt"] = {"max_abs_roll_deg": max(abs(math.degrees(s[1])) for s in imu),
                           "max_abs_pitch_deg": max(abs(math.degrees(s[2])) for s in imu),
                           "frame_id": imu[0][8], "samples": len(imu)}

    # commands and rest segments (from /cmd_vel header stamps)
    if cmd:
        nz = [c for c in cmd if abs(c[1]) > 1e-9 or abs(c[2]) > 1e-9]
        res["cmd_vel"] = {"count": len(cmd), "nonzero_count": len(nz),
                          "first_stamp_s": cmd[0][0], "last_stamp_s": cmd[-1][0],
                          "first_nonzero_stamp_s": nz[0][0] if nz else None,
                          "last_nonzero_stamp_s": nz[-1][0] if nz else None,
                          "max_abs_linear_x": max(abs(c[1]) for c in cmd),
                          "max_abs_angular_z": max(abs(c[2]) for c in cmd),
                          "unique_setpoints": sorted({(round(c[1], 4), round(c[2], 4)) for c in cmd})}
        if nz and clocks:
            t_first_nz, t_last_nz = nz[0][0], nz[-1][0]
            res["cmd_vel"]["initial_zero_command_span_before_first_nonzero_s"] = t_first_nz - cmd[0][0]
            res["cmd_vel"]["final_zero_command_span_after_last_nonzero_s"] = cmd[-1][0] - t_last_nz
            # stationarity check in rest windows using odom twist and imu gyro z
            def rest_stats(a, b):
                od = [s for s in odom if a <= s[0] <= b]
                im = [s for s in imu if a <= s[0] <= b]
                g = [s for s in gt if a <= s[0] <= b]
                gdisp = math.hypot(g[-1][1] - g[0][1], g[-1][2] - g[0][2]) if len(g) > 1 else None
                return {"window_sim_s": [a, b], "duration_s": b - a,
                        "odom_samples": len(od),
                        "max_abs_odom_linear_x": max([abs(s[4]) for s in od] or [0]),
                        "max_abs_odom_angular_z": max([abs(s[5]) for s in od] or [0]),
                        "imu_samples": len(im),
                        "max_abs_imu_gyro_z": max([abs(s[4]) for s in im] or [0]),
                        "gt_displacement_m": gdisp}
            res["initial_rest"] = rest_stats(cmd[0][0], t_first_nz - 0.05)
            res["final_rest"] = rest_stats(t_last_nz + 1.0, cmd[-1][0])

    res["tf_frames"] = dict(sorted(tf_pairs.items()))
    res["tf_static_frames"] = dict(sorted(tf_static_pairs.items()))

    files = {}
    for f in sorted(os.listdir(bag_dir)):
        p = os.path.join(bag_dir, f)
        if os.path.isfile(p):
            files[f] = {"sha256": sha256(p), "bytes": os.path.getsize(p)}
    res["bag_files"] = files
    mres = os.path.join(run_dir, "motion_result.json")
    if os.path.exists(mres):
        mr = json.load(open(mres))
        res["motion_commander"] = {k: mr[k] for k in ("reason", "max_abs_roll_deg_live", "max_abs_pitch_deg_live")}
    with open(out_json, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
