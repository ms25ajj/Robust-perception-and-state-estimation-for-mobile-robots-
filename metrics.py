"""metrics.py - frozen evaluation metrics and detectors for WP2 (O2).

All angular differences use wrap_to_pi -> (-pi, pi].
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- angles
def wrap_to_pi(a):
    """Wrap angle(s) in radians to the half-open interval (-pi, pi].

    +179 deg vs -179 deg -> 2 deg.  Exactly -pi (and odd multiples) map to +pi.
    """
    a = np.asarray(a, dtype=float)
    w = np.mod(a + np.pi, 2 * np.pi) - np.pi          # [-pi, pi)
    w = np.where(w == -np.pi, np.pi, w)               # (-pi, pi]
    # values numerically equal to -pi through rounding
    w = np.where(np.isclose(w, -np.pi, atol=1e-12, rtol=0), np.pi, w)
    return w if w.ndim else float(w)


def rot2(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


# ---------------------------------------------------------------- time association
def interpolate_reference(t_ref, xy_ref, yaw_ref, t_query, extra: dict | None = None):
    """Linear interpolation of the reference to query stamps, NO extrapolation.

    Position: linear.  Heading: linear on unwrapped yaw (equivalent to SLERP for
    planar rotations).  Optional extra channels (e.g. roll, pitch) are linear.
    Returns (mask_inside, xy, yaw_unwrapped, extras).
    """
    t_ref = np.asarray(t_ref, float)
    t_query = np.asarray(t_query, float)
    if len(t_ref) < 2 or not np.all(np.diff(t_ref) > 0):
        raise ValueError("reference timestamps must be strictly increasing")
    eps = 1e-9
    mask = (t_query >= t_ref[0] - eps) & (t_query <= t_ref[-1] + eps)
    tq = np.clip(t_query[mask], t_ref[0], t_ref[-1])
    xy = np.column_stack([np.interp(tq, t_ref, np.asarray(xy_ref)[:, i]) for i in range(2)])
    yaw = np.interp(tq, t_ref, np.unwrap(np.asarray(yaw_ref, float)))
    ex = {}
    if extra:
        for k, v in extra.items():
            ex[k] = np.interp(tq, t_ref, np.asarray(v, float))
    return mask, xy, yaw, ex


# ---------------------------------------------------------------- alignment
def initial_pose_align(xy, yaw):
    """Express a trajectory in its own first pose frame (no scaling, no time shift)."""
    xy = np.asarray(xy, float)
    yaw = np.asarray(yaw, float)
    rel = (xy - xy[0]) @ rot2(yaw[0])
    ryaw = wrap_to_pi(np.unwrap(yaw) - yaw[0])
    return rel, ryaw


def position_error_stats(e):
    e = np.asarray(e, float)
    return {
        "samples": int(len(e)),
        "rmse_m": float(np.sqrt(np.mean(e ** 2))),
        "mean_m": float(np.mean(e)),
        "median_m": float(np.median(e)),
        "max_m": float(np.max(e)),
        "final_m": float(e[-1]),
    }


def heading_error_stats(h):
    h = wrap_to_pi(np.asarray(h, float))
    return {
        "rmse_deg": float(np.degrees(np.sqrt(np.mean(h ** 2)))),
        "mean_abs_deg": float(np.degrees(np.mean(np.abs(h)))),
        "max_abs_deg": float(np.degrees(np.max(np.abs(h)))),
        "final_deg": float(np.degrees(h[-1])),
    }


def evaluate_initial_pose(est_xy, est_yaw, ref_xy, ref_yaw):
    """Primary metric: initial-pose-aligned errors. Inputs already time-associated."""
    e_rel, e_yaw = initial_pose_align(est_xy, est_yaw)
    r_rel, r_yaw = initial_pose_align(ref_xy, ref_yaw)
    pos_err = np.linalg.norm(e_rel - r_rel, axis=1)
    head_err = wrap_to_pi(np.unwrap(e_yaw) - np.unwrap(r_yaw))
    out = {"position": position_error_stats(pos_err), "heading": heading_error_stats(head_err)}
    out["x_rmse_m"] = float(np.sqrt(np.mean((e_rel[:, 0] - r_rel[:, 0]) ** 2)))
    out["y_rmse_m"] = float(np.sqrt(np.mean((e_rel[:, 1] - r_rel[:, 1]) ** 2)))
    return out, {"est_rel": e_rel, "ref_rel": r_rel, "pos_err": pos_err, "head_err": head_err}


def se2_align(src, dst):
    """Rigid 2D alignment (Umeyama/Kabsch, no scaling) mapping src -> dst.

    Minimises sum ||R src_i + t - dst_i||^2 over R in SO(2), t in R^2.
    """
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    ms, md = src.mean(0), dst.mean(0)
    H = (src - ms).T @ (dst - md)
    U, _, Vt = np.linalg.svd(H)
    D = np.eye(2)
    if np.linalg.det(Vt.T @ U.T) < 0:
        D[1, 1] = -1.0
    R = Vt.T @ D @ U.T
    t = md - R @ ms
    theta = float(np.arctan2(R[1, 0], R[0, 0]))
    return R, t, theta


def evaluate_se2(est_xy, est_yaw, ref_xy, ref_yaw):
    """Secondary metric: SE(2)-aligned ATE over the full trajectory."""
    est_xy = np.asarray(est_xy, float)
    ref_xy = np.asarray(ref_xy, float)
    R, t, theta = se2_align(est_xy, ref_xy)
    aligned = est_xy @ R.T + t
    err = np.linalg.norm(aligned - ref_xy, axis=1)
    head = wrap_to_pi(np.unwrap(est_yaw) + theta - np.unwrap(ref_yaw))
    degenerate = bool(np.linalg.matrix_rank(est_xy - est_xy.mean(0), tol=1e-9) < 1 or
                      np.linalg.matrix_rank(ref_xy - ref_xy.mean(0), tol=1e-9) < 1)
    out = {"ate_position": position_error_stats(err), "heading_after_alignment": heading_error_stats(head),
           "alignment_rotation_deg": float(np.degrees(theta)), "alignment_translation_m": [float(t[0]), float(t[1])],
           "alignment_degenerate_no_spread": degenerate,
           "scaling": "none (rigid)"}
    return out, {"aligned": aligned, "err": err, "head_err": head}


def rpe(t, est_xy, est_yaw, ref_xy, ref_yaw, delta_s, tol_s=0.05):
    """Relative pose error over a fixed time interval delta_s (Sturm et al. style).

    For each i the partner j is the sample nearest t_i + delta_s (within tol_s).
    E = inv(dQ) * dP with dP estimate relative motion, dQ reference relative motion.
    """
    t = np.asarray(t, float)
    n = len(t)
    trans, rots = [], []
    j_all = np.searchsorted(t, t + delta_s)
    for i in range(n):
        j = j_all[i]
        cands = [k for k in (j - 1, j) if i < k < n]
        if not cands:
            continue
        k = min(cands, key=lambda k: abs(t[k] - (t[i] + delta_s)))
        if abs(t[k] - (t[i] + delta_s)) > tol_s:
            continue
        # estimate relative motion in body frame at i
        dp = rot2(-est_yaw[i]) @ (np.asarray(est_xy[k]) - np.asarray(est_xy[i]))
        dth_p = wrap_to_pi(est_yaw[k] - est_yaw[i])
        dq = rot2(-ref_yaw[i]) @ (np.asarray(ref_xy[k]) - np.asarray(ref_xy[i]))
        dth_q = wrap_to_pi(ref_yaw[k] - ref_yaw[i])
        e_t = rot2(-dth_q) @ (dp - dq)
        trans.append(float(np.linalg.norm(e_t)))
        rots.append(float(wrap_to_pi(dth_p - dth_q)))
    if not trans:
        return {"delta_s": delta_s, "pairs": 0}
    trans = np.asarray(trans); rots = np.asarray(rots)
    return {"delta_s": delta_s, "pairs": int(len(trans)),
            "translation_rmse_m": float(np.sqrt(np.mean(trans ** 2))),
            "translation_median_m": float(np.median(trans)),
            "translation_max_m": float(np.max(trans)),
            "rotation_rmse_deg": float(np.degrees(np.sqrt(np.mean(rots ** 2)))),
            "rotation_max_abs_deg": float(np.degrees(np.max(np.abs(rots))))}


# ---------------------------------------------------------------- tilt flag
def tilt_flag(t, roll, pitch, threshold_deg=5.0, source=""):
    """Pre-declared tilt flag. Reported, never used to drop samples from primary metrics."""
    t = np.asarray(t, float)
    roll = np.degrees(np.asarray(roll, float))
    pitch = np.degrees(np.asarray(pitch, float))
    flag = (np.abs(roll) > threshold_deg) | (np.abs(pitch) > threshold_deg)
    out = {"source": source, "threshold_deg": threshold_deg, "samples": int(len(t)),
           "flagged_samples": int(flag.sum()),
           "flagged_fraction": float(flag.mean()) if len(t) else 0.0,
           "flagged_pct": float(100 * flag.mean()) if len(t) else 0.0,
           "triggered": bool(flag.any()),
           "onset_sim_s": float(t[np.argmax(flag)]) if flag.any() else None,
           "onset_elapsed_s": float(t[np.argmax(flag)] - t[0]) if flag.any() else None,
           "peak_abs_roll_deg": float(np.max(np.abs(roll))) if len(t) else None,
           "peak_abs_pitch_deg": float(np.max(np.abs(pitch))) if len(t) else None,
           "peak_abs_tilt_deg": float(np.max(np.maximum(np.abs(roll), np.abs(pitch)))) if len(t) else None}
    if flag.any():
        k = int(np.argmax(np.maximum(np.abs(roll), np.abs(pitch))))
        out["peak_tilt_sim_s"] = float(t[k])
    return out, flag


# ---------------------------------------------------------------- rest detection
def rolling_std_time(t, x, window_s):
    """Centred rolling standard deviation over a time window of length window_s."""
    t = np.asarray(t, float); x = np.asarray(x, float)
    n = len(t)
    c1 = np.r_[0.0, np.cumsum(x)]
    c2 = np.r_[0.0, np.cumsum(x * x)]
    lo = np.searchsorted(t, t - window_s / 2, side="left")
    hi = np.searchsorted(t, t + window_s / 2, side="right")
    cnt = np.maximum(hi - lo, 1)
    m = (c1[hi] - c1[lo]) / cnt
    v = (c2[hi] - c2[lo]) / cnt - m * m
    return np.sqrt(np.maximum(v, 0.0))


def contiguous_runs(mask):
    runs = []
    i, n = 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs


def detect_rest_windows(imu_t, gyro_z, odom_t, odom_v, odom_w, rules,
                        cmd_t=None, cmd_v=None, cmd_w=None, cmd_usable=False):
    """Sensor-based rest detection (never uses ground truth).

    A sample is at rest when:
      * wheel odometry |v| < odom_abs_linear_mps and |w| < odom_abs_angular_radps
        (latest odom sample at or before the IMU stamp, zero-order hold),
      * IMU gyro-z centred rolling std < gyro_z_rolling_std_radps,
      * AND, only when /cmd_vel is usable on the simulation clock, the latest
        command at or before the stamp is zero (|vx|,|wz| <= cmd_zero_tolerance).
    Contiguous runs of at least min_duration_s are rest windows.
    """
    imu_t = np.asarray(imu_t, float)
    rs = rolling_std_time(imu_t, gyro_z, rules["gyro_rolling_window_s"])
    io = np.searchsorted(odom_t, imu_t, side="right") - 1
    valid_o = io >= 0
    io_c = np.clip(io, 0, None)
    v = np.abs(np.asarray(odom_v)[io_c]); w = np.abs(np.asarray(odom_w)[io_c])
    odom_still = valid_o & (v < rules["odom_abs_linear_mps"]) & (w < rules["odom_abs_angular_radps"])
    imu_still = rs < rules["gyro_z_rolling_std_radps"]
    rest = odom_still & imu_still
    mode = "sensor_only_fallback_odom_plus_imu"
    cmd_zero = None
    if cmd_usable and cmd_t is not None and len(cmd_t):
        ic = np.searchsorted(cmd_t, imu_t, side="right") - 1
        tol = rules["cmd_zero_tolerance"]
        cmd_zero = np.zeros(len(imu_t), bool)
        ok = ic >= 0
        icc = np.clip(ic, 0, None)
        cmd_zero[ok] = (np.abs(np.asarray(cmd_v)[icc][ok]) <= tol) & (np.abs(np.asarray(cmd_w)[icc][ok]) <= tol)
        # before the first command the command state is unknown -> not counted as commanded rest
        rest = rest & cmd_zero
        mode = "cmd_vel_zero_and_sensor_stationarity"
    windows = []
    for i, j in contiguous_runs(rest):
        dur = float(imu_t[j] - imu_t[i])
        if dur >= rules["min_duration_s"]:
            windows.append({"start_sim_s": float(imu_t[i]), "end_sim_s": float(imu_t[j]),
                            "duration_s": dur, "imu_samples": int(j - i + 1),
                            "index_start": int(i), "index_end": int(j)})
    return {"mode": mode, "windows": windows, "rest_mask": rest, "gyro_rolling_std": rs,
            "odom_still_mask": odom_still, "imu_still_mask": imu_still, "cmd_zero_mask": cmd_zero}
