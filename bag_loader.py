"""bag_loader.py - read ROS 2 MCAP bags directly (mcap + mcap-ros2-support).

Every stream is returned sorted by HEADER stamp (never bag-log / arrival order),
with strict monotonic de-duplication (first occurrence of an identical header
stamp is kept).  Ordering diagnostics (backward steps in arrival order,
duplicates removed) are kept so the sorting step is auditable.
"""
from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

TOPICS = {
    "odom": "/odom",
    "imu": "/imu",
    "gt": "/ground_truth/pose",
    "scan": "/scan",
    "cmd": "/cmd_vel",
    "tf": "/tf",
    "tf_static": "/tf_static",
    "clock": "/clock",
}


def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_bag_path(path) -> Path:
    p = Path(path)
    if p.is_dir():
        files = sorted(p.glob("*.mcap"))
        if not files:
            raise FileNotFoundError(f"no .mcap file in {p}")
        if len(files) > 1:
            raise ValueError(f"more than one .mcap in {p}; pass the file explicitly")
        return files[0]
    return p


def quat_to_rpy(x, y, z, w):
    """Standard aerospace ZYX Euler angles (roll, pitch, yaw) in radians."""
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    sp = np.clip(2 * (w * y - z * x), -1.0, 1.0)
    pitch = np.arcsin(sp)
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def stamp_of(header) -> float:
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def sort_and_dedup(t, arrays: dict, log_time=None):
    """Stable-sort rows by header stamp t and drop repeated stamps (keep first in arrival order).

    Returns (t_sorted, arrays_sorted, diagnostics).
    """
    t = np.asarray(t, dtype=float)
    n = len(t)
    diag = {"count_arrival_order": int(n)}
    if n == 0:
        return t, {k: np.asarray(v) for k, v in arrays.items()}, diag
    d = np.diff(t)
    diag["backward_header_steps_in_arrival_order"] = int((d < 0).sum())
    diag["nonincreasing_header_steps_in_arrival_order"] = int((d <= 0).sum())
    diag["max_backward_header_step_s"] = float(max(0.0, -d.min())) if n > 1 else 0.0
    order = np.argsort(t, kind="stable")
    ts = t[order]
    keep = np.ones(len(ts), dtype=bool)
    if len(ts) > 1:
        keep[1:] = ts[1:] > ts[:-1]
    diag["duplicate_header_stamps_removed"] = int((~keep).sum())
    sel = order[keep]
    out = {k: np.asarray(v)[sel] for k, v in arrays.items()}
    t_out = t[sel]
    if len(t_out) > 1:
        g = np.diff(t_out)
        diag["median_gap_s"] = float(np.median(g))
        diag["max_gap_s"] = float(g.max())
        diag["strictly_increasing_after_sort"] = bool(np.all(g > 0))
    diag["first_header_s"] = float(t_out[0])
    diag["last_header_s"] = float(t_out[-1])
    return t_out, out, diag


@dataclass
class Stream:
    t: np.ndarray
    data: dict = field(default_factory=dict)
    diag: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.t)


@dataclass
class RunData:
    path: str
    sha256: str
    streams: dict
    topic_counts: dict
    topic_types: dict
    tf_static: list
    scan_meta: dict
    cmd_time_basis: dict


def load_bag(path) -> RunData:
    p = resolve_bag_path(path)
    raw = defaultdict(lambda: defaultdict(list))
    stamps = defaultdict(list)
    counts = defaultdict(int)
    types = {}
    tf_static = []
    scan_meta = {}
    with open(p, "rb") as fh:
        for schema, ch, msg, dec in make_reader(fh, decoder_factories=[DecoderFactory()]).iter_decoded_messages():
            topic = ch.topic
            counts[topic] += 1
            types[topic] = schema.name
            lt = msg.log_time * 1e-9
            if topic == "/odom":
                q = dec.pose.pose.orientation
                r, pch, yw = quat_to_rpy(q.x, q.y, q.z, q.w)
                pos = dec.pose.pose.position
                stamps[topic].append(stamp_of(dec.header))
                s = raw[topic]
                s["x"].append(pos.x); s["y"].append(pos.y)
                s["yaw"].append(yw); s["roll"].append(r); s["pitch"].append(pch)
                s["v"].append(dec.twist.twist.linear.x)
                s["w"].append(dec.twist.twist.angular.z)
                s["log"].append(lt)
                s["frame"].append((dec.header.frame_id, dec.child_frame_id))
            elif topic == "/imu":
                q = dec.orientation
                r, pch, yw = quat_to_rpy(q.x, q.y, q.z, q.w)
                stamps[topic].append(stamp_of(dec.header))
                s = raw[topic]
                s["wx"].append(dec.angular_velocity.x); s["wy"].append(dec.angular_velocity.y)
                s["wz"].append(dec.angular_velocity.z)
                s["ax"].append(dec.linear_acceleration.x); s["ay"].append(dec.linear_acceleration.y)
                s["az"].append(dec.linear_acceleration.z)
                s["roll"].append(r); s["pitch"].append(pch); s["yaw"].append(yw)
                s["ori_cov_zero"].append(bool(np.all(np.asarray(dec.orientation_covariance) == 0)))
                s["log"].append(lt)
                s["frame"].append(dec.header.frame_id)
            elif topic == "/ground_truth/pose":
                for tf in dec.transforms:
                    if (tf.header.frame_id, tf.child_frame_id) != ("default", "burger"):
                        continue
                    q = tf.transform.rotation
                    r, pch, yw = quat_to_rpy(q.x, q.y, q.z, q.w)
                    tr = tf.transform.translation
                    stamps[topic].append(stamp_of(tf.header))
                    s = raw[topic]
                    s["x"].append(tr.x); s["y"].append(tr.y); s["z"].append(tr.z)
                    s["roll"].append(r); s["pitch"].append(pch); s["yaw"].append(yw)
                    s["log"].append(lt)
            elif topic == "/scan":
                stamps[topic].append(stamp_of(dec.header))
                s = raw[topic]
                s["ranges"].append(np.asarray(dec.ranges, dtype=float))
                s["log"].append(lt)
                if not scan_meta:
                    scan_meta = dict(angle_min=float(dec.angle_min), angle_increment=float(dec.angle_increment),
                                     range_min=float(dec.range_min), range_max=float(dec.range_max),
                                     beams=int(len(dec.ranges)), frame_id=dec.header.frame_id)
            elif topic == "/cmd_vel":
                tw = dec.twist if hasattr(dec, "twist") else dec
                stamps[topic].append(stamp_of(dec.header) if hasattr(dec, "header") else lt)
                s = raw[topic]
                s["vx"].append(tw.linear.x); s["wz"].append(tw.angular.z)
                s["log"].append(lt)
            elif topic == "/tf_static":
                for tf in dec.transforms:
                    tr, q = tf.transform.translation, tf.transform.rotation
                    tf_static.append(dict(parent=tf.header.frame_id, child=tf.child_frame_id,
                                          translation=[tr.x, tr.y, tr.z], rotation_xyzw=[q.x, q.y, q.z, q.w]))

    streams = {}
    for topic, t in stamps.items():
        arrays = {k: (v if k in ("ranges", "frame") else np.asarray(v, dtype=float)) for k, v in raw[topic].items()}
        if "ranges" in arrays or "frame" in arrays:
            # object arrays need index selection
            tt, _, diag = sort_and_dedup(t, {})
            order = np.argsort(np.asarray(t, float), kind="stable")
            ts_all = np.asarray(t, float)[order]
            keep = np.ones(len(ts_all), bool)
            if len(ts_all) > 1:
                keep[1:] = ts_all[1:] > ts_all[:-1]
            sel = order[keep]
            out = {}
            for k, v in arrays.items():
                out[k] = [v[i] for i in sel] if k in ("ranges", "frame") else np.asarray(v)[sel]
            streams[topic] = Stream(tt, out, diag)
        else:
            tt, out, diag = sort_and_dedup(t, arrays)
            streams[topic] = Stream(tt, out, diag)

    cmd_basis = determine_cmd_time_basis(streams)
    return RunData(str(p), sha256_of(p), streams, dict(counts), types, tf_static, scan_meta, cmd_basis)


def determine_cmd_time_basis(streams: dict, tol_s: float = 5.0) -> dict:
    """Decide whether /cmd_vel header stamps are on the simulation clock.

    moving_run_2 stores /cmd_vel with wall-clock (epoch) header stamps while all
    sensor streams use simulation time, so its commands cannot be placed on the
    sensor timeline and the sensor-only rest fallback is used.
    """
    cmd = streams.get("/cmd_vel")
    ref = streams.get("/odom")
    if cmd is None or len(cmd) == 0:
        return {"cmd_vel_present": False, "usable_on_sim_clock": False,
                "reason": "/cmd_vel absent from bag"}
    if ref is None or len(ref) == 0:
        return {"cmd_vel_present": True, "usable_on_sim_clock": False, "reason": "/odom absent"}
    lo, hi = ref.t[0] - tol_s, ref.t[-1] + tol_s
    inside = np.mean((cmd.t >= lo) & (cmd.t <= hi))
    ok = bool(inside > 0.99)
    return {"cmd_vel_present": True, "usable_on_sim_clock": ok,
            "fraction_cmd_headers_within_odom_span": float(inside),
            "cmd_header_span_s": [float(cmd.t[0]), float(cmd.t[-1])],
            "odom_header_span_s": [float(ref.t[0]), float(ref.t[-1])],
            "reason": ("/cmd_vel header stamps are on the simulation clock" if ok else
                       "/cmd_vel header stamps are not on the simulation clock (wall-clock epoch stamps); "
                       "commands cannot be placed on the sensor timeline")}
