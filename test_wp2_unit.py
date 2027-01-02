"""Unit tests for WP2 method corrections.  Run: .venv/bin/python -m pytest -v test_wp2_unit.py"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from bag_loader import sort_and_dedup  # noqa: E402
from metrics import (wrap_to_pi, interpolate_reference, se2_align, evaluate_se2, evaluate_initial_pose,  # noqa: E402
                     tilt_flag, detect_rest_windows, rpe, rot2)
from estimators import icp_point_to_point, lidar_icp_odometry  # noqa: E402
from bag_loader import Stream  # noqa: E402

RULES = json.loads((HERE / "evaluation_rules.json").read_text())
D = np.degrees
R = np.radians


# ------------------------------------------------------------ wrap test across +/- pi
@pytest.mark.parametrize("a_deg,b_deg,expected_deg", [
    (179.0, -179.0, -2.0),   # signed difference +358 deg -> -2 deg (magnitude 2, not 358)
    (-179.0, 179.0, 2.0),    # signed difference -358 deg -> +2 deg
    (180.0, -180.0, 0.0),
    (-180.0, 180.0, 0.0),
    (350.0, -350.0, -20.0),
    (190.0, 170.0, 20.0),
    (90.0, 45.0, 45.0),
])
def test_wrap_difference_across_pi(a_deg, b_deg, expected_deg):
    d = wrap_to_pi(R(a_deg) - R(b_deg))
    assert D(d) == pytest.approx(expected_deg, abs=1e-9)


def test_wrap_plus179_vs_minus179_magnitude_is_2_not_358():
    assert abs(D(wrap_to_pi(R(179.0) - R(-179.0)))) == pytest.approx(2.0, abs=1e-9)
    assert abs(D(wrap_to_pi(R(-179.0) - R(179.0)))) == pytest.approx(2.0, abs=1e-9)


def test_wrap_range_is_minus_pi_exclusive_plus_pi_inclusive():
    x = np.linspace(-10 * np.pi, 10 * np.pi, 20001)
    w = wrap_to_pi(x)
    assert np.all(w > -np.pi - 1e-12) and np.all(w <= np.pi + 1e-12)
    assert wrap_to_pi(-np.pi) == pytest.approx(np.pi)
    assert wrap_to_pi(np.pi) == pytest.approx(np.pi)
    assert wrap_to_pi(3 * np.pi) == pytest.approx(np.pi)
    assert wrap_to_pi(-3 * np.pi) == pytest.approx(np.pi)
    # continuity: small steps across the branch cut stay small
    a = np.linspace(np.pi - 0.01, np.pi + 0.01, 21)
    assert np.max(np.abs(wrap_to_pi(np.diff(wrap_to_pi(a))))) < 0.01


def test_heading_rmse_uses_wrap():
    t = np.arange(5.0)
    est_yaw = R(np.array([179.0, 179.5, -179.5, -179.0, 180.0]))
    ref_yaw = R(np.array([-179.0, -179.5, 179.5, 179.0, -180.0]))
    xy = np.zeros((5, 2))
    res, _ = evaluate_initial_pose(xy, est_yaw - est_yaw[0] + est_yaw[0], xy, ref_yaw)
    # errors of about 2 deg, never ~358 deg
    assert res["heading"]["rmse_deg"] < 3.0


# ------------------------------------------------------------ ordering
def test_out_of_order_sort_and_dedup():
    t = [0.0, 0.1, 0.3, 0.2, 0.4, 0.4, 0.35, 0.5]
    x = [0, 1, 3, 2, 4, 40, 35, 5]
    ts, out, diag = sort_and_dedup(t, {"x": x})
    assert np.all(np.diff(ts) > 0)
    assert ts.tolist() == [0.0, 0.1, 0.2, 0.3, 0.35, 0.4, 0.5]
    assert out["x"].tolist() == [0, 1, 2, 3, 35, 4, 5]   # first arrival of duplicate 0.4 kept
    assert diag["backward_header_steps_in_arrival_order"] == 2
    assert diag["duplicate_header_stamps_removed"] == 1


def test_real_bags_sorted(tmp_path):
    from bag_loader import load_bag
    for p in [HERE.parent / "evidence_revision_v2/recordings/moving_run_2_0.mcap",
              HERE.parent / "wp1_pilot/pilot_run_3_bag"]:
        if not p.exists():
            pytest.skip("bag not present")
        d = load_bag(p)
        for topic in ("/odom", "/imu", "/ground_truth/pose", "/scan"):
            s = d.streams[topic]
            assert np.all(np.diff(s.t) > 0), topic
            assert s.diag["backward_header_steps_in_arrival_order"] > 0  # bursts exist, sorting needed


# ------------------------------------------------------------ interpolation
def test_interpolation_no_extrapolation_and_unwrapped_yaw():
    t_ref = np.array([0.0, 1.0, 2.0])
    yaw = R(np.array([170.0, 180.0, 190.0]))  # crosses +pi
    xy = np.column_stack([t_ref, 2 * t_ref])
    q = np.array([-0.5, 0.5, 1.5, 2.0, 2.5])
    m, ixy, iyaw, _ = interpolate_reference(t_ref, xy, yaw, q)
    assert m.tolist() == [False, True, True, True, False]
    assert ixy[:, 0] == pytest.approx([0.5, 1.5, 2.0])
    assert D(wrap_to_pi(iyaw)) == pytest.approx([175.0, -175.0, -170.0])


# ------------------------------------------------------------ rest detection
def _synthetic_rest_signals(seed=0):
    rng = np.random.default_rng(seed)
    ti = np.arange(0, 30, 0.005)
    wz = rng.normal(0, 2e-4, len(ti))
    moving = (ti >= 10) & (ti < 20)
    wz[moving] += 0.3
    to = np.arange(0, 30, 0.02)
    v = np.where((to >= 10) & (to < 20), 0.12, 0.0)
    w = np.where((to >= 10) & (to < 20), 0.3, 0.0)
    tc = np.arange(0, 30, 0.05)
    cv = np.where((tc >= 9.5) & (tc < 20), 0.12, 0.0)
    cw = np.where((tc >= 9.5) & (tc < 20), 0.3, 0.0)
    return ti, wz, to, v, w, tc, cv, cw


def test_sensor_rest_detection_cmd_mode():
    ti, wz, to, v, w, tc, cv, cw = _synthetic_rest_signals()
    d = detect_rest_windows(ti, wz, to, v, w, RULES["rest_detection"], tc, cv, cw, cmd_usable=True)
    assert d["mode"] == "cmd_vel_zero_and_sensor_stationarity"
    assert len(d["windows"]) == 2
    w0 = d["windows"][0]
    assert w0["start_sim_s"] == pytest.approx(0.0, abs=0.3)
    assert w0["end_sim_s"] <= 9.5 + 1e-9          # command starts at 9.5 s, before motion at 10 s
    assert w0["end_sim_s"] > 9.0
    assert d["windows"][1]["start_sim_s"] >= 20.0


def test_sensor_rest_detection_fallback_without_cmd():
    ti, wz, to, v, w, tc, cv, cw = _synthetic_rest_signals()
    d = detect_rest_windows(ti, wz, to, v, w, RULES["rest_detection"], tc, cv, cw, cmd_usable=False)
    assert d["mode"] == "sensor_only_fallback_odom_plus_imu"
    assert len(d["windows"]) == 2
    assert d["windows"][0]["end_sim_s"] > 9.5      # without commands the window ends at motion onset
    assert d["windows"][0]["end_sim_s"] < 10.3


def test_rest_detection_minimum_duration():
    ti, wz, to, v, w, *_ = _synthetic_rest_signals()
    # make a 1 s stop in the middle of motion: must not qualify (< 2 s)
    short = (ti >= 14) & (ti < 15)
    wz[short] = np.random.default_rng(1).normal(0, 2e-4, short.sum())
    v = v.copy(); w = w.copy()
    v[(to >= 14) & (to < 15)] = 0; w[(to >= 14) & (to < 15)] = 0
    d = detect_rest_windows(ti, wz, to, v, w, RULES["rest_detection"], cmd_usable=False)
    assert all(not (13.5 < x["start_sim_s"] < 14.5) for x in d["windows"])


def test_rest_detection_does_not_use_ground_truth_signature():
    import inspect
    sig = inspect.signature(detect_rest_windows)
    assert not any("gt" in p or "ref" in p for p in sig.parameters)


# ------------------------------------------------------------ tilt flag
def test_tilt_flag_reports_onset_fraction_peak():
    t = np.arange(0, 10, 0.1)
    roll = np.zeros_like(t); pitch = np.zeros_like(t)
    pitch[t >= 6] = R(7.0)
    roll[t >= 8] = R(-12.0)
    out, flag = tilt_flag(t, roll, pitch, 5.0, "test")
    assert out["triggered"]
    assert out["onset_sim_s"] == pytest.approx(6.0)
    assert out["flagged_fraction"] == pytest.approx(0.4)
    assert out["peak_abs_roll_deg"] == pytest.approx(12.0)
    assert out["peak_abs_pitch_deg"] == pytest.approx(7.0)
    out2, _ = tilt_flag(t, roll * 0, pitch * 0, 5.0)
    assert not out2["triggered"] and out2["onset_sim_s"] is None


def test_tilt_threshold_strict():
    t = np.array([0.0, 1.0])
    out, _ = tilt_flag(t, R([5.0, 0]), R([0, -5.0]), 5.0)
    assert not out["triggered"]


# ------------------------------------------------------------ SE(2) ATE
def test_se2_known_transform_recovery():
    rng = np.random.default_rng(3)
    src = np.cumsum(rng.normal(size=(200, 2)) * 0.1, axis=0)
    theta = R(37.0); tr = np.array([1.5, -0.7])
    dst = src @ rot2(theta).T + tr
    Rm, t, th = se2_align(src, dst)
    assert th == pytest.approx(theta, abs=1e-10)
    assert t == pytest.approx(tr, abs=1e-10)
    yaw = np.zeros(len(src))
    res, _ = evaluate_se2(src, yaw, dst, yaw + theta)
    assert res["ate_position"]["rmse_m"] < 1e-10
    assert res["heading_after_alignment"]["rmse_deg"] < 1e-8


def test_se2_no_scaling():
    src = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    dst = 2.0 * src
    Rm, t, th = se2_align(src, dst)
    assert np.linalg.det(Rm) == pytest.approx(1.0)
    assert np.allclose(Rm.T @ Rm, np.eye(2))
    res, _ = evaluate_se2(src, np.zeros(4), dst, np.zeros(4))
    assert res["ate_position"]["rmse_m"] > 0.1   # scale difference is not absorbed


def test_se2_reflection_handled():
    src = np.array([[0, 0], [1, 0], [2, 0.5], [3, 0.2]], float)
    dst = src * np.array([1, -1])
    Rm, _, _ = se2_align(src, dst)
    assert np.linalg.det(Rm) == pytest.approx(1.0)


def test_initial_pose_alignment_removes_origin_offset():
    t = np.linspace(0, 5, 50)
    ref = np.column_stack([t, 0.5 * t]) + np.array([-2.0, 1.0])
    est = np.column_stack([t, 0.5 * t]) @ rot2(R(30)).T + np.array([3.0, -4.0])
    res, _ = evaluate_initial_pose(est, np.full(len(t), R(30)), ref, np.zeros(len(t)))
    assert res["position"]["rmse_m"] < 1e-10


def test_rpe_zero_for_identical_trajectories():
    t = np.arange(0, 10, 0.02)
    xy = np.column_stack([t * 0.1, np.sin(t) * 0.2])
    yaw = np.unwrap(np.arctan2(np.gradient(xy[:, 1]), np.gradient(xy[:, 0])))
    r = rpe(t, xy, yaw, xy, yaw, 1.0)
    assert r["pairs"] > 0 and r["translation_rmse_m"] < 1e-12


# ------------------------------------------------------------ ICP failure counting
P = dict(RULES["lidar_icp"])
META = {"angle_min": 0.0, "angle_increment": 2 * np.pi / 360, "range_min": 0.12, "range_max": 3.5}


def test_icp_empty_scan_fails():
    r = icp_point_to_point(np.zeros((0, 2)), np.zeros((0, 2)), P)
    assert r["reason"] == "insufficient_finite_points" and not r["converged"]


def test_icp_recovers_known_transform():
    rng = np.random.default_rng(0)
    dst = rng.uniform(-2, 2, (150, 2))
    th = R(3.0); tr = np.array([0.05, -0.02])
    src = (dst - tr) @ rot2(th)   # dst = R src + t
    r = icp_point_to_point(src, dst, P)
    assert r["reason"] is None and r["converged"]
    assert np.arctan2(r["R"][1, 0], r["R"][0, 0]) == pytest.approx(th, abs=1e-6)
    assert r["t"] == pytest.approx(tr, abs=1e-6)


def _scan_from_points(points_xy):
    """Build 360 ranges for points lying on beam directions (nearest)."""
    rng = np.full(360, np.inf)
    if len(points_xy) == 0:
        return rng
    ang = np.mod(np.arctan2(points_xy[:, 1], points_xy[:, 0]), 2 * np.pi)
    idx = np.mod(np.round(ang / META["angle_increment"]).astype(int), 360)
    rr = np.linalg.norm(points_xy, axis=1)
    for i, r in zip(idx, rr):
        rng[i] = min(rng[i], r)
    return rng


def test_lidar_failure_counting_empty_world():
    n = 12
    st = Stream(np.arange(n) * 0.2, {"ranges": [np.full(360, np.inf) for _ in range(n)]})
    summ, traj, recs = lidar_icp_odometry(st, META, P)
    assert summ["total_scans"] == n
    assert summ["attempted_pairs"] == n - 1
    assert summ["failed_pairs"] == n - 1
    assert summ["converged_pairs"] == 0
    assert summ["failure_reasons"]["insufficient_finite_points"] == n - 1
    assert summ["coverage_pct"] == 0.0
    assert np.allclose(traj["xy"], traj["xy"][0])


def test_lidar_degenerate_single_point_and_collinear():
    few = [np.array([[1.0, 0.0], [1.1, 0.0]])] * 5
    st = Stream(np.arange(5) * 0.2, {"ranges": [_scan_from_points(p) for p in few]})
    summ, _, _ = lidar_icp_odometry(st, META, P)
    assert summ["failed_pairs"] == 4 and summ["coverage_pct"] == 0.0


def test_lidar_counts_mixed_valid_and_empty():
    rng = np.random.default_rng(5)
    room = np.vstack([np.column_stack([np.linspace(-3, 3, 200), np.full(200, 2.0)]),
                      np.column_stack([np.linspace(-3, 3, 200), np.full(200, -2.0)]),
                      np.column_stack([np.full(200, 2.5), np.linspace(-2, 2, 200)]),
                      np.column_stack([np.full(200, -2.5), np.linspace(-2, 2, 200)])])
    scans = []
    for k in range(10):
        if k in (4, 5):
            scans.append(np.full(360, np.inf))
        else:
            shift = np.array([0.01 * k, 0.0])
            scans.append(_scan_from_points(room - shift))
    st = Stream(np.arange(10) * 0.2, {"ranges": scans})
    summ, traj, recs = lidar_icp_odometry(st, META, P)
    assert summ["attempted_pairs"] == 9
    assert summ["failed_pairs"] + summ["converged_pairs"] == 9
    assert summ["failure_reasons"]["insufficient_finite_points"] >= 2
    assert summ["converged_pairs"] >= 5
    assert len(traj["t"]) == 10


def test_lidar_no_scans():
    st = Stream(np.zeros(0), {"ranges": []})
    summ, traj, _ = lidar_icp_odometry(st, META, P)
    assert summ["total_scans"] == 0 and traj is None
