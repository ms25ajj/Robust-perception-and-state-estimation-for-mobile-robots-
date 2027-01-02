#!/usr/bin/env python3
"""evaluate_run.py - evaluate one ROS 2 MCAP bag under the frozen WP2 rules.

Usage:
  python evaluate_run.py BAG_OR_DIR [--rules evaluation_rules.json] [--out DIR] [--name NAME]

Outputs: <name>_results.json, <name>_eval.png, <name>_summary.md, <name>_icp_pairs.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from bag_loader import load_bag  # noqa: E402
from estimators import (wheel_odometry, imu_estimators, estimate_rest_bias,  # noqa: E402
                        reference_assisted_bias_legacy, lidar_icp_odometry)
from metrics import (wrap_to_pi, interpolate_reference, evaluate_initial_pose, evaluate_se2,  # noqa: E402
                     rpe, tilt_flag, detect_rest_windows)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def associate(t_est, xy_est, yaw_est, gt, extra_est=None):
    m, rxy, ryaw, ex = interpolate_reference(gt.t, np.column_stack([gt.data["x"], gt.data["y"]]),
                                            gt.data["yaw"], t_est,
                                            extra={"roll": gt.data["roll"], "pitch": gt.data["pitch"]})
    out = {"t": np.asarray(t_est)[m], "xy": np.asarray(xy_est)[m], "yaw": np.asarray(yaw_est)[m],
           "ref_xy": rxy, "ref_yaw": ryaw, "ref_roll": ex["roll"], "ref_pitch": ex["pitch"],
           "excluded_outside_gt": int((~m).sum()), "mask": m}
    if extra_est:
        for k, v in extra_est.items():
            out[k] = np.asarray(v)[m]
    return out


def full_metrics(a, rules, heading_override=None):
    yaw = a["yaw"] if heading_override is None else heading_override
    prim, series = evaluate_initial_pose(a["xy"], yaw, a["ref_xy"], a["ref_yaw"])
    sec, sseries = evaluate_se2(a["xy"], yaw, a["ref_xy"], a["ref_yaw"])
    rp = {f"{d:g}s": rpe(a["t"], a["xy"], yaw, a["ref_xy"], a["ref_yaw"], d) for d in rules["rpe_deltas_s"]}
    res = {"associated_samples": int(len(a["t"])),
           "excluded_outside_ground_truth": a["excluded_outside_gt"],
           "span_sim_s": [float(a["t"][0]), float(a["t"][-1])],
           "primary_initial_pose_aligned": prim,
           "secondary_se2_aligned_ate": sec,
           "secondary_rpe": rp,
           "gt_path_length_m": float(np.linalg.norm(np.diff(a["ref_xy"], axis=0), axis=1).sum())}
    return res, series, sseries


def level_segment(a, series, gt_flag_on_est, heading_override=None):
    """Metrics on samples not flagged by GT tilt, using the full-run alignment."""
    keep = ~gt_flag_on_est
    if keep.sum() < 2:
        return {"samples": int(keep.sum()), "note": "fewer than 2 level samples"}
    pe = series["pos_err"][keep]
    he = series["head_err"][keep]
    return {"samples": int(keep.sum()),
            "primary_initial_pose_aligned": {
                "position": {"rmse_m": float(np.sqrt(np.mean(pe ** 2))), "mean_m": float(np.mean(pe)),
                             "median_m": float(np.median(pe)), "max_m": float(np.max(pe))},
                "heading": {"rmse_deg": float(np.degrees(np.sqrt(np.mean(he ** 2))))}},
            "caveat": "subset of the full-run aligned error series; alignment not reset, accumulated error carried over"}


def evaluate(bag, rules_path, out_dir, name=None):
    rules = json.loads(Path(rules_path).read_text())
    rules_eval = dict(rules)
    rules_eval["rpe_deltas_s"] = [1.0, 5.0]
    run = load_bag(bag)
    S = run.streams
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    name = name or Path(run.path).parent.name
    if name == "bag":
        name = Path(run.path).parent.parent.name
    gt = S["/ground_truth/pose"]
    report = {
        "run": name, "bag_path": run.path, "bag_sha256": run.sha256,
        "rules_file": str(Path(rules_path).resolve()), "rules_sha256": sha(rules_path),
        "rules_version": rules["version"],
        "topic_counts": run.topic_counts,
        "ordering_diagnostics": {k: v.diag for k, v in S.items()},
        "cmd_vel_time_basis": run.cmd_time_basis,
        "tf_static_present": bool(run.tf_static),
        "tf_static": run.tf_static,
    }

    # ---------------- rest detection (sensors only)
    rr = rules["rest_detection"]
    imu = S["/imu"]; odom = S["/odom"]
    cmd = S.get("/cmd_vel")
    usable = run.cmd_time_basis.get("usable_on_sim_clock", False)
    det = detect_rest_windows(imu.t, imu.data["wz"], odom.t, odom.data["v"], odom.data["w"], rr,
                              cmd_t=None if cmd is None else cmd.t,
                              cmd_v=None if cmd is None else cmd.data["vx"],
                              cmd_w=None if cmd is None else cmd.data["wz"],
                              cmd_usable=usable)
    det_fallback = detect_rest_windows(imu.t, imu.data["wz"], odom.t, odom.data["v"], odom.data["w"], rr,
                                       cmd_usable=False)
    sel = det["windows"][0] if det["windows"] else None
    bias = estimate_rest_bias(imu, sel)
    legacy = reference_assisted_bias_legacy(gt, imu)
    report["rest_detection"] = {
        "mode": det["mode"],
        "fallback_reason": None if usable else run.cmd_time_basis.get("reason"),
        "windows": [{k: v for k, v in w.items() if not k.startswith("index")} for w in det["windows"]],
        "selected_window": None if sel is None else {k: v for k, v in sel.items() if not k.startswith("index")},
        "sensor_only_windows_for_reference": [{k: v for k, v in w.items() if not k.startswith("index")}
                                              for w in det_fallback["windows"]],
        "sensor_based_bias": bias,
        "legacy_reference_assisted_bias": legacy,
        "bias_difference_sensor_minus_legacy": {
            "wz_radps": bias["wz_bias_radps"] - legacy["wz_bias_radps"],
            "ax_mps2": bias["ax_bias_mps2"] - legacy["ax_bias_mps2"],
            "ay_mps2": bias["ay_bias_mps2"] - legacy["ay_bias_mps2"]},
    }

    # ---------------- tilt flags
    thr = rules["tilt_flag"]["threshold_deg"]
    tf_imu, flag_imu = tilt_flag(imu.t, imu.data["roll"], imu.data["pitch"], thr, "IMU quaternion")
    tf_gt, flag_gt = tilt_flag(gt.t, gt.data["roll"], gt.data["pitch"], thr, "ground truth")
    tf_od, _ = tilt_flag(odom.t, odom.data["roll"], odom.data["pitch"], thr, "wheel odometry pose")
    report["tilt_flag"] = {"threshold_deg": thr, "imu_quaternion": tf_imu, "ground_truth": tf_gt,
                           "wheel_odometry_pose": tf_od,
                           "note": "reported only; flagged samples retained in all primary full-run metrics"}

    estimators = {}
    plot_data = {}

    def gt_flag_interp(a):
        # GT tilt flag at estimate stamps: flagged if nearest-in-time GT sample flagged (via interpolated |tilt| > thr)
        return (np.abs(np.degrees(a["ref_roll"])) > thr) | (np.abs(np.degrees(a["ref_pitch"])) > thr)

    # ---------------- wheel odometry
    wo = wheel_odometry(odom)
    a = associate(wo["t"], wo["xy"], wo["yaw"], gt)
    res, series, _ = full_metrics(a, rules_eval)
    if tf_gt["triggered"]:
        res["level_segment_gt_tilt"] = level_segment(a, series, gt_flag_interp(a))
    estimators["wheel_odometry"] = res
    plot_data["wheel_odometry"] = (a, series)

    # ---------------- IMU
    im = imu_estimators(imu, bias)
    a = associate(im["t"], im["accel_xy"], im["gyro_yaw"], gt,
                  extra_est={"quat_yaw": im["quat_yaw"], "nobias": im["gyro_yaw_no_bias"]})
    res, series, _ = full_metrics(a, rules_eval)  # position = accel double integration; heading = gyro
    # quaternion heading (position unchanged)
    _, qseries = evaluate_initial_pose(a["xy"], a["quat_yaw"], a["ref_xy"], a["ref_yaw"])
    q_head = qseries["head_err"]
    _, nseries = evaluate_initial_pose(a["xy"], a["nobias"], a["ref_xy"], a["ref_yaw"])
    res["components"] = {
        "gyro_heading_bias_corrected": {"heading": res["primary_initial_pose_aligned"]["heading"]},
        "gyro_heading_no_bias": {"heading": {"rmse_deg": float(np.degrees(np.sqrt(np.mean(nseries["head_err"] ** 2)))),
                                             "final_deg": float(np.degrees(nseries["head_err"][-1]))}},
        "imu_quaternion_heading": {"heading": {"rmse_deg": float(np.degrees(np.sqrt(np.mean(q_head ** 2)))),
                                               "max_abs_deg": float(np.degrees(np.max(np.abs(q_head)))),
                                               "final_deg": float(np.degrees(q_head[-1]))},
                                   "orientation_covariance_all_zero": im["orientation_covariance_all_zero"]},
        "accelerometer_double_integrated_position": {"position": res["primary_initial_pose_aligned"]["position"],
                                                     "max_speed_mps": float(np.max(im["accel_speed"])),
                                                     "final_speed_mps": float(im["accel_speed"][-1])},
    }
    # legacy-bias sensitivity for gyro heading
    im_leg = imu_estimators(imu, legacy)
    a_leg = associate(im_leg["t"], im_leg["accel_xy"], im_leg["gyro_yaw"], gt)
    _, lser = evaluate_initial_pose(a_leg["xy"], a_leg["yaw"], a_leg["ref_xy"], a_leg["ref_yaw"])
    res["legacy_bias_sensitivity"] = {
        "gyro_heading_rmse_deg_with_legacy_bias": float(np.degrees(np.sqrt(np.mean(lser["head_err"] ** 2)))),
        "accel_position_rmse_m_with_legacy_bias": float(np.sqrt(np.mean(lser["pos_err"] ** 2)))}
    if tf_gt["triggered"]:
        res["level_segment_gt_tilt"] = level_segment(a, series, gt_flag_interp(a))
    estimators["imu_yaw_only"] = res
    plot_data["imu_yaw_only"] = (a, series)

    # ---------------- LiDAR ICP
    lp = rules["lidar_icp"]
    lever = tuple(lp["lever_arm_base_scan_to_base_footprint_m"])
    lever_src = "rules default (model SDF)"
    for tf in run.tf_static:
        if tf["child"].strip("/") == "base_scan":
            lever = tuple(tf["translation"][:2]); lever_src = "/tf_static base_link -> base_scan"
    if "/scan" in S and len(S["/scan"]):
        summ, traj, recs = lidar_icp_odometry(S["/scan"], run.scan_meta, lp, lever)
    else:
        summ, traj, recs = {"total_scans": 0, "attempted_pairs": 0, "converged_pairs": 0, "failed_pairs": 0,
                            "failure_reasons": {}, "coverage_pct": 0.0}, None, []
    summ["lever_arm_xy_m"] = list(lever); summ["lever_arm_source"] = lever_src
    if traj is not None:
        a = associate(traj["t"], traj["xy"], traj["yaw"], gt)
        res, series, _ = full_metrics(a, rules_eval)
        if tf_gt["triggered"]:
            res["level_segment_gt_tilt"] = level_segment(a, series, gt_flag_interp(a))
        res["icp"] = summ
        if summ["converged_pairs"] == 0:
            res["interpretation"] = ("no ICP pair converged; the chained trajectory is the held initial pose, "
                                     "so its error equals the ground-truth displacement from the start and is not a scan-matching result")
        estimators["lidar_icp"] = res
        plot_data["lidar_icp"] = (a, series)
    else:
        estimators["lidar_icp"] = {"icp": summ}
    report["estimators"] = estimators

    # ICP pair log
    if recs:
        with open(out_dir / f"{name}_icp_pairs.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(recs[0].keys())); w.writeheader(); w.writerows(recs)

    # ---------------- plots
    fig, axs = plt.subplots(2, 2, figsize=(13, 10))
    g_rel = None
    colors = {"wheel_odometry": "tab:blue", "imu_yaw_only": "tab:orange", "lidar_icp": "tab:green"}
    ax = axs[0, 0]
    for k, (a, s) in plot_data.items():
        if g_rel is None:
            g_rel = s["ref_rel"]
            ax.plot(g_rel[:, 0], g_rel[:, 1], "k-", lw=2, label="ground truth")
        if k == "imu_yaw_only":
            continue
        ax.plot(s["est_rel"][:, 0], s["est_rel"][:, 1], color=colors[k], label=k)
    ax.set_title(f"{name}: initial-pose-aligned trajectories"); ax.axis("equal"); ax.legend(); ax.grid(alpha=.3)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax = axs[0, 1]
    t0 = gt.t[0]
    for k, (a, s) in plot_data.items():
        ax.plot(a["t"] - t0, s["pos_err"], color=colors[k], label=k)
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_title("initial-pose-aligned position error"); ax.set_xlabel("elapsed sim time (s)"); ax.set_ylabel("error (m)"); ax.legend(); ax.grid(alpha=.3)
    ax = axs[1, 0]
    for k, (a, s) in plot_data.items():
        ax.plot(a["t"] - t0, np.degrees(s["head_err"]), color=colors[k], label=("IMU gyro heading" if k == "imu_yaw_only" else k))
    if "imu_yaw_only" in plot_data:
        a, _ = plot_data["imu_yaw_only"]
        _, qs = evaluate_initial_pose(a["xy"], a["quat_yaw"], a["ref_xy"], a["ref_yaw"])
        ax.plot(a["t"] - t0, np.degrees(qs["head_err"]), color="tab:red", ls="--", label="IMU quaternion heading")
    ax.set_title("wrapped heading error"); ax.set_xlabel("elapsed sim time (s)"); ax.set_ylabel("deg"); ax.legend(); ax.grid(alpha=.3)
    ax = axs[1, 1]
    ax.plot(imu.t - t0, np.degrees(imu.data["roll"]), label="IMU roll", color="tab:purple")
    ax.plot(imu.t - t0, np.degrees(imu.data["pitch"]), label="IMU pitch", color="tab:brown")
    ax.plot(gt.t - t0, np.degrees(gt.data["pitch"]), label="GT pitch", color="k", ls=":")
    ax.axhline(thr, color="r", ls="--", lw=1); ax.axhline(-thr, color="r", ls="--", lw=1, label=f"+/-{thr:g} deg flag")
    for wdw in det["windows"]:
        ax.axvspan(wdw["start_sim_s"] - t0, wdw["end_sim_s"] - t0, color="tab:green", alpha=.15)
    if tf_gt["onset_sim_s"] is not None:
        ax.axvline(tf_gt["onset_sim_s"] - t0, color="r", lw=1)
    ax.set_title("tilt (green band = sensor-detected rest)"); ax.set_xlabel("elapsed sim time (s)"); ax.set_ylabel("deg"); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}_eval.png", dpi=130)
    plt.close(fig)

    (out_dir / f"{name}_results.json").write_text(json.dumps(report, indent=2, default=float))
    (out_dir / f"{name}_summary.md").write_text(summary_table(report))
    return report


def summary_table(rep):
    L = [f"# {rep['run']} evaluation summary", "",
         f"Rules: {rep['rules_file']} (sha256 {rep['rules_sha256'][:16]}...)", "",
         "| Estimator | Samples | Init-pose pos RMSE (m) | mean | median | max | Init-pose heading RMSE (deg) | SE(2) ATE RMSE (m) | RPE 1 s trans (m) | RPE 5 s trans (m) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k, e in rep["estimators"].items():
        if "primary_initial_pose_aligned" not in e:
            continue
        p = e["primary_initial_pose_aligned"]; s = e["secondary_se2_aligned_ate"]["ate_position"]
        r1 = e["secondary_rpe"]["1s"].get("translation_rmse_m", float("nan"))
        r5 = e["secondary_rpe"]["5s"].get("translation_rmse_m", float("nan"))
        L.append(f"| {k} | {e['associated_samples']} | {p['position']['rmse_m']:.4f} | {p['position']['mean_m']:.4f} | "
                 f"{p['position']['median_m']:.4f} | {p['position']['max_m']:.4f} | {p['heading']['rmse_deg']:.3f} | "
                 f"{s['rmse_m']:.4f} | {r1:.4f} | {r5:.4f} |")
    rd = rep["rest_detection"]
    L += ["", f"Rest detection mode: {rd['mode']}; selected window: {rd['selected_window']}",
          f"Sensor-based bias wz = {rd['sensor_based_bias']['wz_bias_radps']:.6e} rad/s; legacy GT-assisted wz = {rd['legacy_reference_assisted_bias']['wz_bias_radps']:.6e} rad/s"]
    t = rep["tilt_flag"]
    for src in ("imu_quaternion", "ground_truth"):
        x = t[src]
        L.append(f"Tilt flag ({x['source']}): triggered={x['triggered']}, flagged {x['flagged_pct']:.2f} %, onset sim {x['onset_sim_s']}, "
                 f"peak |roll| {x['peak_abs_roll_deg']:.3f} deg, peak |pitch| {x['peak_abs_pitch_deg']:.3f} deg")
    icp = rep["estimators"].get("lidar_icp", {}).get("icp", {})
    L.append(f"ICP: total_scans {icp.get('total_scans')}, attempted {icp.get('attempted_pairs')}, converged {icp.get('converged_pairs')}, "
             f"failed {icp.get('failed_pairs')}, coverage {icp.get('coverage_pct', 0):.2f} %, reasons {icp.get('failure_reasons')}")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bag")
    ap.add_argument("--rules", default=str(HERE / "evaluation_rules.json"))
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    rep = evaluate(a.bag, a.rules, a.out, a.name)
    print(summary_table(rep))


if __name__ == "__main__":
    main()
