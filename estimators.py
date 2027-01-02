"""estimators.py - baseline estimators for WP2.

* wheel odometry baseline: /odom pose (odom -> base_footprint).
* IMU yaw-only baseline: gyro-z integration with sensor-based rest bias; the
  accelerometer double-integrated planar position and the IMU quaternion
  heading are computed and reported separately.
* LiDAR point-to-point ICP scan-to-scan odometry with explicit failure counting.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from metrics import wrap_to_pi


# ---------------------------------------------------------------- wheel odometry
def wheel_odometry(odom_stream):
    d = odom_stream.data
    return {"t": odom_stream.t.copy(), "xy": np.column_stack([d["x"], d["y"]]),
            "yaw": np.unwrap(d["yaw"]), "roll": d["roll"], "pitch": d["pitch"]}


# ---------------------------------------------------------------- rest bias
def estimate_rest_bias(imu_stream, window):
    """Mean gyro-z and planar accelerometer readings inside a rest window (inclusive)."""
    d = imu_stream.data
    if window is None:
        return {"available": False, "wz_bias_radps": 0.0, "ax_bias_mps2": 0.0, "ay_bias_mps2": 0.0,
                "note": "no qualifying rest window; zero bias used"}
    m = (imu_stream.t >= window["start_sim_s"] - 1e-12) & (imu_stream.t <= window["end_sim_s"] + 1e-12)
    return {"available": True, "window_sim_s": [window["start_sim_s"], window["end_sim_s"]],
            "duration_s": window["duration_s"], "imu_samples": int(m.sum()),
            "wz_bias_radps": float(np.mean(d["wz"][m])),
            "wz_std_radps": float(np.std(d["wz"][m])),
            "ax_bias_mps2": float(np.mean(d["ax"][m])),
            "ay_bias_mps2": float(np.mean(d["ay"][m])),
            "az_mean_mps2": float(np.mean(d["az"][m]))}


def reference_assisted_bias_legacy(gt_stream, imu_stream, speed_threshold=0.01):
    """Legacy (pre-WP2) bias window: from GT start to the first GT sample whose
    finite-difference planar speed exceeds 0.01 m/s.  Reported ONLY for comparison."""
    g = gt_stream.data
    t = gt_stream.t
    sp = np.r_[0.0, np.linalg.norm(np.diff(np.column_stack([g["x"], g["y"]]), axis=0), axis=1) / np.diff(t)]
    mv = np.where(sp > speed_threshold)[0]
    end = float(t[mv[0]]) if len(mv) else float(t[-1])
    win = {"start_sim_s": float(t[0]), "end_sim_s": end, "duration_s": end - float(t[0])}
    b = estimate_rest_bias(imu_stream, win)
    b["method"] = "legacy_ground_truth_speed_selected_still_window"
    return b


# ---------------------------------------------------------------- IMU
def integrate_gyro_yaw(t, wz):
    t = np.asarray(t, float); wz = np.asarray(wz, float)
    dt = np.diff(t)
    inc = 0.5 * (wz[:-1] + wz[1:]) * dt
    return np.r_[0.0, np.cumsum(inc)]


def strapdown_planar(yaw, ax, ay, az, t, ax_b=0.0, ay_b=0.0, g=9.81):
    """Planar strapdown: rotate bias-corrected body specific force by yaw, remove
    gravity assuming level ground, integrate velocity then position (trapezoidal),
    zero initial velocity.  Same formulation as the earlier notebook analysis."""
    n = len(t)
    dt = np.diff(t)
    abx, aby = ax - ax_b, ay - ay_b
    c, s = np.cos(yaw), np.sin(yaw)
    awx = c * abx - s * aby
    awy = s * abx + c * aby
    a_mid_x = 0.5 * (awx[:-1] + awx[1:])
    a_mid_y = 0.5 * (awy[:-1] + awy[1:])
    vel = np.zeros((n, 2)); pos = np.zeros((n, 2))
    vel[1:, 0] = np.cumsum(a_mid_x * dt)
    vel[1:, 1] = np.cumsum(a_mid_y * dt)
    pos[1:, 0] = np.cumsum(0.5 * (vel[:-1, 0] + vel[1:, 0]) * dt)
    pos[1:, 1] = np.cumsum(0.5 * (vel[:-1, 1] + vel[1:, 1]) * dt)
    speed = np.linalg.norm(vel, axis=1)
    return pos, vel, speed


def imu_estimators(imu_stream, bias):
    d = imu_stream.data
    t = imu_stream.t
    yaw_gyro = integrate_gyro_yaw(t, d["wz"] - bias["wz_bias_radps"])
    yaw_gyro_nobias = integrate_gyro_yaw(t, d["wz"])
    pos, vel, speed = strapdown_planar(yaw_gyro, d["ax"], d["ay"], d["az"], t,
                                       bias["ax_bias_mps2"], bias["ay_bias_mps2"])
    return {"t": t.copy(), "gyro_yaw": yaw_gyro, "gyro_yaw_no_bias": yaw_gyro_nobias,
            "accel_xy": pos, "accel_speed": speed,
            "quat_yaw": np.unwrap(d["yaw"]), "roll": d["roll"], "pitch": d["pitch"],
            "orientation_covariance_all_zero": bool(np.all(d["ori_cov_zero"]))}


# ---------------------------------------------------------------- LiDAR ICP
def scan_to_points(ranges, meta, min_points):
    r = np.asarray(ranges, float)
    ang = meta["angle_min"] + np.arange(len(r)) * meta["angle_increment"]
    ok = np.isfinite(r) & (r >= meta["range_min"]) & (r <= meta["range_max"])
    return np.column_stack([r[ok] * np.cos(ang[ok]), r[ok] * np.sin(ang[ok])])


def icp_point_to_point(src, dst, p):
    """2D point-to-point ICP aligning src (current scan) to dst (reference scan).

    Returns dict with R, t (mapping current-scan points into the reference frame),
    iterations, converged flag, inliers, mean inlier residual and reason.
    Initialisation: identity (no odometry / IMU prior).
    """
    res = {"R": np.eye(2), "t": np.zeros(2), "iterations": 0, "converged": False,
           "inliers": 0, "residual_m": float("nan"), "reason": None}
    if len(src) < p["min_finite_points"] or len(dst) < p["min_finite_points"]:
        res["reason"] = "insufficient_finite_points"
        return res
    tree = cKDTree(dst)
    R = np.eye(2); t = np.zeros(2)
    cur = src.copy()
    prev_rmse = np.inf
    for it in range(1, p["max_iterations"] + 1):
        dist, idx = tree.query(cur, k=1)
        m = dist <= p["max_correspondence_distance_m"]
        n_in = int(m.sum())
        res["iterations"] = it
        res["inliers"] = n_in
        if n_in < p["min_inliers"]:
            res["reason"] = "insufficient_inliers"
            return res
        a = cur[m]; b = dst[idx[m]]
        ca, cb = a.mean(0), b.mean(0)
        H = (a - ca).T @ (b - cb)
        U, S, Vt = np.linalg.svd(H)
        D = np.eye(2)
        if np.linalg.det(Vt.T @ U.T) < 0:
            D[1, 1] = -1
        Ri = Vt.T @ D @ U.T
        ti = cb - Ri @ ca
        cur = cur @ Ri.T + ti
        R = Ri @ R; t = Ri @ t + ti
        dist2, idx2 = tree.query(cur, k=1)
        m2 = dist2 <= p["max_correspondence_distance_m"]
        rmse = float(np.sqrt(np.mean(dist2[m2] ** 2))) if m2.any() else float("inf")
        res["residual_m"] = rmse
        step_t = float(np.hypot(*ti)); step_r = abs(float(np.arctan2(Ri[1, 0], Ri[0, 0])))
        if (step_t < p["convergence_translation_m"] and step_r < p["convergence_rotation_rad"]) or \
           abs(prev_rmse - rmse) < p["convergence_rmse_change_m"]:
            res["converged"] = True
            break
        prev_rmse = rmse
    res["R"], res["t"] = R, t
    if not res["converged"]:
        res["reason"] = "not_converged_max_iterations"
        return res
    if not np.isfinite(res["residual_m"]):
        res["reason"] = "nonfinite_residual"
        return res
    if res["residual_m"] > p["max_residual_m"]:
        res["reason"] = "residual_above_limit"
        return res
    jump_t = float(np.hypot(*t)); jump_r = abs(float(wrap_to_pi(np.arctan2(R[1, 0], R[0, 0]))))
    if jump_t > p["max_step_translation_m"] or jump_r > p["max_step_rotation_rad"]:
        res["reason"] = "excessive_step_jump"
        return res
    return res


def lidar_icp_odometry(scan_stream, meta, p, lever_xy=(-0.032, 0.0)):
    """Scan-to-scan point-to-point ICP odometry in the base_footprint frame.

    Reference for scan k is the most recent ACCEPTED scan (failed scans are not
    used as references).  A failed pair contributes an identity increment (the
    pose is held) and is counted; it is never dropped silently.
    """
    t = scan_stream.t
    ranges = scan_stream.data["ranges"]
    n = len(t)
    reasons = ["insufficient_finite_points", "insufficient_inliers", "not_converged_max_iterations",
               "nonfinite_residual", "residual_above_limit", "excessive_step_jump"]
    counts = {r: 0 for r in reasons}
    finite_counts = []
    pts = []
    for r in ranges:
        q = scan_to_points(r, meta, p["min_finite_points"])
        finite_counts.append(int(len(q)))
        pts.append(q[::p["downsample_step"]])
    scans_insufficient = int(sum(c < p["min_finite_points"] for c in finite_counts))
    pose_R = np.eye(2); pose_t = np.zeros(2)
    traj = [dict(t=float(t[0]) if n else None, x=0.0, y=0.0, yaw=0.0, failed=False, reason=None)] if n else []
    records = []
    ref = 0
    for k in range(1, n):
        r = icp_point_to_point(pts[k], pts[ref], p)
        failed = r["reason"] is not None
        if failed:
            counts[r["reason"]] += 1
            R_inc, t_inc = np.eye(2), np.zeros(2)
        else:
            R_inc, t_inc = r["R"], r["t"]
            ref = k
        pose_t = pose_R @ t_inc + pose_t
        pose_R = pose_R @ R_inc
        yaw = float(np.arctan2(pose_R[1, 0], pose_R[0, 0]))
        traj.append(dict(t=float(t[k]), x=float(pose_t[0]), y=float(pose_t[1]), yaw=yaw,
                         failed=bool(failed), reason=r["reason"]))
        records.append({"scan_index": k, "t_sim_s": float(t[k]), "failed": bool(failed), "reason": r["reason"],
                        "iterations": r["iterations"], "inliers": r["inliers"],
                        "residual_m": r["residual_m"] if np.isfinite(r["residual_m"]) else None})
    attempted = max(n - 1, 0)
    failed_pairs = int(sum(counts.values()))
    converged = attempted - failed_pairs
    summary = {
        "total_scans": int(n),
        "scans_with_insufficient_finite_points": scans_insufficient,
        "attempted_pairs": int(attempted),
        "converged_pairs": int(converged),
        "failed_pairs": failed_pairs,
        "failure_reasons": counts,
        "coverage_pct": float(100.0 * converged / attempted) if attempted else 0.0,
        "median_finite_points_per_scan": float(np.median(finite_counts)) if finite_counts else 0.0,
        "parameters": p,
    }
    if n == 0:
        return summary, None, records
    ts = np.array([d["t"] for d in traj])
    ps = np.array([[d["x"], d["y"]] for d in traj])
    ys = np.unwrap(np.array([d["yaw"] for d in traj]))
    # base_scan -> base_footprint: p_B = p_S - R(yaw) * lever (scan yaw offset 0)
    lx, ly = lever_xy
    pb = np.column_stack([ps[:, 0] - (np.cos(ys) * lx - np.sin(ys) * ly),
                          ps[:, 1] - (np.sin(ys) * lx + np.cos(ys) * ly)])
    return summary, {"t": ts, "xy": pb, "yaw": ys,
                     "failed": np.array([d["failed"] for d in traj])}, records
