# IPR stage: everything done up to the IPR submission (16 November 2026)

This package holds the recordings, analysis and report files from the work done up to the Interim Project Report (IPR), submitted on 16 November 2026. It contains the IPR-stage files of version 3 of the release package (`ipr_stage/`), plus the main IPR recording and the IPR notebooks. The work done after the IPR (WP1 to WP6) is in the separate package `after_ipr_wp1_to_wp6.zip`.

The main IPR recording, `moving_run_2`, is included in `data/moving_run_2/`. The relative symbolic link `ipr_analysis/evidence_revision_v2/recordings/moving_run_2_0.mcap` points to it.

## Contents

| Path | Content |
|---|---|
| `moving_run_2_analysis.ipynb` | **IPR Colab notebook (v1)**, wheel odometry against ground truth on `moving_run_2`, with saved outputs. Identical copy of `ipr_analysis/colab/moving_run_2_analysis.ipynb` |
| `moving_run_2_analysis_v2.ipynb` | **IPR Colab notebook (v2)**, adding IMU-only dead reckoning and LiDAR scan matching, with saved outputs. Identical copy of `ipr_analysis/colab/moving_run_2_analysis_v2.ipynb` |
| `data/moving_run_2/` | The main IPR recording (`moving_run_2_0.mcap`, SHA-256 `be067c62...d15ad`, and `metadata.yaml`) |
| `notebook/ipr_stage_analysis.ipynb` | Notebook of graphs and analysis for the IPR stage, executed with outputs saved; code cells are hidden |
| `notebook/ipr_stage_analysis.html` | The same notebook exported as HTML without code, so it opens in any web browser |
| `tools/bag_loader.py` | Read-only MCAP loader from the WP2 evaluation code, used by the IPR-stage notebook |
| `requirements.txt` | Pinned Python package versions |
| `SHA256SUMS` | SHA-256 of every file in this package |
| `earlier_recordings/moving_run_1/` | Earlier recording from 5 November 2026 (about 139.8 s, 44,203 messages; topics `/cmd_vel`, `/scan`, `/odom`, `/imu`, `/world/default/pose/info`) |
| `earlier_recordings/rosbag2_2026_11_05-03_57_40/` | Earlier recording from 5 November 2026 (about 91.8 s, 22,960 messages; topics `/scan`, `/odom`, `/imu`) |
| `repeat_attempts_20261108/repeat_20261108_225348/` | Repeat attempt of 8 November 2026 that aborted before any nonzero command (3.1 s). Kept as safety and failure evidence |
| `repeat_attempts_20261108/repeat_20261108_230219/` | Repeat attempt of 8 November 2026 in which the commands were recorded but the robot did not move (ground-truth path about 3.7 micrometres). Not a valid moving-trajectory benchmark; see its `RESULT_README.md` and `motion_validation.json` |
| `ipr_analysis/analysis/` | Offline analysis of `moving_run_2` used for the IPR: `analyze_recording.py`, `verify_results.py`, results, plots and the numbered model and bridge excerpts |
| `ipr_analysis/colab/` | Google Colab notebooks for the `moving_run_2` analysis (v1 and v2), their build and verification scripts, Colab packages and result folders |
| `ipr_analysis/evidence_revision/`, `ipr_analysis/evidence_revision_v2/` | Evidence audits and segmentation checks of `moving_run_2`. The recording link in `evidence_revision_v2/recordings/` points to `data/moving_run_2/` |
| `ipr_report/` | The submitted IPR (`STUDENTNUMBER-Mohan-Chand IPR.docx` and `.pdf`) and `References_and_Appendices.pdf` |

## Sanitisation

Local paths were replaced in the same way as in version 2: `/home/igstech` became `/home/<user>`, the host name in ROS log paths became `<host>`, the user name in the Gazebo partition name became `<user>`, and the upload path of the `moving_run_2` copy became `<uploaded_copy_of_moving_run_2_0.mcap>`. The recording files themselves are unchanged; their SHA-256 values are listed in `SHA256SUMS`. Compiled Python cache folders (`__pycache__`) were not included.

## Notebooks

- The two IPR notebooks at the top level, `moving_run_2_analysis.ipynb` and `moving_run_2_analysis_v2.ipynb`, are the executed Colab notebooks. They ask for the `moving_run_2_0.mcap` file when rerun; it is in `data/moving_run_2/`. Their saved outputs can be viewed without rerunning.
- `ipr_analysis/colab/execution_failed_v2.ipynb` is kept as a record of a v2 run that stopped with an error; the successful v2 notebook is `moving_run_2_analysis_v2.ipynb`.
- `notebook/ipr_stage_analysis.ipynb` presents only graphs and analysis of the IPR stage. To rerun it, install the requirements and execute it from this package folder:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt pandas jupyter nbconvert
cd notebook && ../.venv/bin/jupyter nbconvert --to notebook --execute --inplace ipr_stage_analysis.ipynb
```

