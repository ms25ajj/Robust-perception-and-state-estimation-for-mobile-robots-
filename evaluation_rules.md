# WP2 frozen evaluation rules (version 1.0.0)

Status: **frozen on 22 December 2026 (IST), before any WP3 data are evaluated.**
Machine-readable form: \`evaluation_rules.json\`. Its SHA-256 is recorded in \`wp2_report.md\` and in every \`*_results.json\`.
Any later change needs a new version number and a note explaining why.

## 1. Time base and ordering
- The time base is the message **header stamp** (simulation time).
- Every stream is **sorted by header stamp** with a stable sort. Bag-log or arrival order is never used. WP1 found header stamps arriving out of order in short bursts on \`/odom\` and \`/ground_truth/pose\`.
- **Strict monotonic de-duplication:** after sorting, only the first arrival of each identical header stamp is kept, so the stamps are strictly increasing. The number of backward steps and removed duplicates is reported for each stream.
- \`/cmd_vel\` counts as usable only if more than 99 % of its header stamps fall within the \`/odom\` header span ± 5 s. Otherwise it is treated as unavailable. In \`moving_run_2\`, \`/cmd_vel\` carries wall-clock epoch stamps.

## 2. Time association with ground truth
- Ground truth (\`/ground_truth/pose\`, default → burger) is **linearly interpolated** to each estimate timestamp.
- Heading is interpolated linearly on the **unwrapped** ground-truth yaw, which is the planar equivalent of SLERP. Errors are wrapped afterwards.
- **No extrapolation:** estimate samples outside the ground-truth header span are excluded and counted.
- No time shift and no scaling.

## 3. Sensor-based rest detection (IMU bias window)
Ground truth is **never** used to choose the bias window.
- **Primary mode** (when \`/cmd_vel\` is usable): the latest command is zero (|vx|, |wz| ≤ 1e-6) **and** the sensors are stationary.
- **Fallback mode** (when \`/cmd_vel\` is absent or not on the simulation clock, as in \`moving_run_2\`): sensor stationarity only, from wheel odometry plus IMU.
- Sensor stationarity means all of the following hold:
  - latest wheel odometry |v| < 0.005 m/s and |w| < 0.01 rad/s;
  - IMU gyro-z centred rolling standard deviation (0.5 s window) < 0.001 rad/s.
- A rest window is a contiguous run lasting **at least 2.0 s**. The **earliest** qualifying window is selected.
- The bias is the mean of gyro z, accel x and accel y over the IMU samples in that window. If no window qualifies, the bias is zero and is reported as unavailable.
- For transparent comparison only, the legacy ground-truth-speed window is recomputed: from the GT start to the first GT speed above 0.01 m/s.

## 4. Roll/pitch tilt flag
- A sample is flagged when **|roll| > 5.0° or |pitch| > 5.0°**. This is checked on the IMU orientation quaternion and, separately, on the ground-truth orientation.
- Reported values: triggered (yes/no), flagged sample count and fraction, onset simulation timestamp and elapsed time, peak |roll|, peak |pitch|.
- Flagged samples are **not removed** from the primary full-run metrics.
- When the flag triggers, metrics over the samples that ground-truth tilt does not flag are reported **alongside** the full-run metrics. They use the full-run alignment, so error accumulated during tilted intervals is carried over.

## 5. Angle wrapping
- \`wrap_to_pi\` maps every angle to **(−π, π]**. It applies to yaw errors, yaw increments, heading RMSE and RPE rotation.
- Unit test: the separation between +179° and −179° must be 2°, not 358°. The signed difference 179° − (−179°) = +358° wraps to −2°.

## 6. LiDAR point-to-point ICP failure counting and coverage
- Method: 2D point-to-point ICP, scan to scan, identity initialisation (no motion prior). The reference is the most recent accepted scan.
- A pair fails if any of these checks fails:
  - fewer than 30 finite points within [range_min, range_max] in either scan (\`insufficient_finite_points\`);
  - fewer than 30 correspondence inliers within 0.25 m (\`insufficient_inliers\`);
  - no convergence within 20 iterations, where convergence means a step below 1e-4 m and 1e-4 rad, or an RMSE change below 1e-6 m (\`not_converged_max_iterations\`);
  - a non-finite residual (\`nonfinite_residual\`);
  - an inlier RMSE above 0.10 m (\`residual_above_limit\`);
  - a per-step jump above 0.5 m or 45° (\`excessive_step_jump\`).
- Scans are downsampled by taking every 4th point.
- A failed pair contributes an identity increment (the pose is held) and is counted. The scan stays in the trajectory.
- Reported values: \`total_scans\`, \`attempted_pairs\` (= total_scans − 1), \`converged_pairs\`, \`failed_pairs\`, \`failure_reasons\`, and \`coverage_pct\` = 100 × converged / attempted.
- The base_scan lever arm is (−0.032, 0) m, taken from \`/tf_static\` when present.

## 7. Metrics
- **Primary: initial-pose-aligned error.** Each trajectory is expressed in its own first associated pose, with no scaling and no time shift. Reported values: position RMSE, mean, median, max and final (m), and heading RMSE, mean absolute, max absolute and final (deg).
- **Secondary: SE(2)-aligned ATE.** A 2D rigid Umeyama/Kabsch alignment without scaling is fitted over the full associated trajectory. Reported values: ATE position RMSE, mean, median and max, and heading RMSE after alignment.
- **Secondary: RPE** over 1 s and 5 s intervals, with translation and rotation RMSE.
