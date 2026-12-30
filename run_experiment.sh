#!/bin/bash
# WP1 scripted launch + motion + MCAP recording pipeline.
# Usage: run_experiment.sh <run_name>        e.g. run_experiment.sh pilot_run_1
# Output: ${HOME}/ros2_ws/bags/<run_name>/  (bag/ plus logs). Refuses to overwrite an existing run.
set -u
# ROS setup scripts reference unset variables, so relax nounset while sourcing.

RUN_NAME="${1:-}"
if [ -z "$RUN_NAME" ]; then echo "usage: $0 <run_name>"; exit 1; fi
WS="${HOME}/ros2_ws"
OUT="$WS/bags/$RUN_NAME"
SCRIPTS="$WS/scripts"
if [ -e "$OUT" ]; then echo "ERROR: $OUT already exists; refusing to overwrite."; exit 1; fi
if pgrep -f 'gz sim' >/dev/null || pgrep -f 'parameter_bridge' >/dev/null; then
  echo "ERROR: a Gazebo/bridge process is already running; not starting another."; pgrep -af 'gz sim|parameter_bridge'; exit 1
fi

set +u
source /opt/ros/jazzy/setup.bash
source "$WS/install/setup.bash"
set -u
export TURTLEBOT3_MODEL=burger
SHARE="$(ros2 pkg prefix turtlebot3_gazebo)/share/turtlebot3_gazebo"
export GZ_SIM_RESOURCE_PATH="$SHARE/models:${GZ_SIM_RESOURCE_PATH:-}"
WORLD="$SHARE/worlds/empty_world.world"
mkdir -p "$OUT"
PIDS_FILE="$OUT/pids.txt"; : > "$PIDS_FILE"

cleanup() {
  echo "[runner] cleanup"
  for pg in $(cat "$PIDS_FILE"); do kill -INT -- -"$pg" 2>/dev/null; done
  sleep 4
  for pg in $(cat "$PIDS_FILE"); do kill -TERM -- -"$pg" 2>/dev/null; done
  sleep 2
  for pg in $(cat "$PIDS_FILE"); do kill -KILL -- -"$pg" 2>/dev/null; done
  sleep 1
  echo "[runner] remaining sim processes:" | tee -a "$OUT/cleanup.txt"
  ps -eo pid,pgid,stat,cmd | grep -E 'gz sim|parameter_bridge|robot_state_publisher|ros2 bag|motion_commander|ruby' | grep -v grep | tee -a "$OUT/cleanup.txt"
}
trap cleanup EXIT

{
  echo "run_name: $RUN_NAME"
  echo "started_local: $(date '+%Y-%m-%d %H:%M:%S %Z')"
  echo "world: $WORLD"
  echo "model: $SHARE/models/turtlebot3_burger/model.sdf"
  echo "bridge: $SHARE/params/turtlebot3_burger_bridge.yaml"
  echo "gz_sim_version: $(gz sim --version 2>&1 | head -1)"
  dpkg-query -W -f='${Package} ${Version}\n' ros-jazzy-ros-gz-bridge ros-jazzy-ros-gz-sim ros-jazzy-gz-sim-vendor ros-jazzy-rosbag2-storage-mcap ros-jazzy-turtlebot3-gazebo
  sha256sum "$WORLD" "$SHARE/models/turtlebot3_burger/model.sdf" "$SHARE/params/turtlebot3_burger_bridge.yaml" "$SHARE/urdf/turtlebot3_burger.urdf" "$SCRIPTS/motion_commander.py" "$SCRIPTS/run_experiment.sh"
} > "$OUT/provenance.txt" 2>&1

echo "[runner] launching Gazebo Sim headless (server only)"
setsid gz sim -r -s -v2 --headless-rendering "$WORLD" > "$OUT/gz.log" 2>&1 < /dev/null &
echo $! >> "$PIDS_FILE"
sleep 6
echo "[runner] spawning burger"
ros2 run ros_gz_sim create -name burger -file "$SHARE/models/turtlebot3_burger/model.sdf" -x 0 -y 0 -z 0.01 > "$OUT/spawn.log" 2>&1
echo "[runner] starting bridge and robot_state_publisher"
setsid ros2 run ros_gz_bridge parameter_bridge --ros-args -p config_file:="$SHARE/params/turtlebot3_burger_bridge.yaml" > "$OUT/bridge.log" 2>&1 < /dev/null &
echo $! >> "$PIDS_FILE"
setsid ros2 launch turtlebot3_gazebo robot_state_publisher.launch.py use_sim_time:=true > "$OUT/rsp.log" 2>&1 < /dev/null &
echo $! >> "$PIDS_FILE"
sleep 5
ros2 topic list -t > "$OUT/topic_list.txt" 2>&1
# Pre-create the command publisher with zero velocity so /cmd_vel exists before recording starts
# (otherwise the recorder only discovers /cmd_vel when the motion commander starts).
setsid python3 "$SCRIPTS/zero_cmd_publisher.py" > "$OUT/zero_cmd.log" 2>&1 < /dev/null &
echo $! >> "$PIDS_FILE"
sleep 2
timeout 10 ros2 topic info /tf_static --verbose > "$OUT/tf_static_info.txt" 2>&1
timeout 10 ros2 topic info /cmd_vel --verbose > "$OUT/cmd_vel_info.txt" 2>&1

cat > "$OUT/qos_overrides.yaml" <<'EOF'
/tf_static:
  history: keep_last
  depth: 10
  reliability: reliable
  durability: transient_local
EOF

echo "[runner] starting recorder"
setsid ros2 bag record -s mcap --disable-keyboard-controls --node-name wp1_recorder \
  --qos-profile-overrides-path "$OUT/qos_overrides.yaml" -o "$OUT/bag" \
  --topics /clock /tf /tf_static /odom /imu /scan /ground_truth/pose /cmd_vel /joint_states \
  > "$OUT/recorder.log" 2>&1 < /dev/null &
REC_PG=$!
echo $REC_PG >> "$PIDS_FILE"
for i in $(seq 1 40); do
  if grep -q "Subscribed to topic '/tf_static'" "$OUT/recorder.log" && grep -q "All requested topics are subscribed" "$OUT/recorder.log"; then break; fi
  sleep 0.5
done
sleep 2

# stop the zero-command publisher so only the motion commander publishes during the run
for pg in $(cat "$PIDS_FILE"); do
  if ps -o cmd= -g "$pg" 2>/dev/null | grep -q zero_cmd_publisher; then kill -INT -- -"$pg" 2>/dev/null; fi
done
sleep 0.5
echo "[runner] running scripted motion"
python3 "$SCRIPTS/motion_commander.py" --log "$OUT/motion_timeline.jsonl" --result "$OUT/motion_result.json" > "$OUT/motion_stdout.txt" 2>&1
MOTION_RC=$?
echo "[runner] motion exit code $MOTION_RC"
sleep 1.5

echo "[runner] stopping recorder"
kill -INT -- -"$REC_PG" 2>/dev/null
for i in $(seq 1 30); do kill -0 -- -"$REC_PG" 2>/dev/null || break; sleep 0.5; done
sleep 1
echo "motion_exit_code: $MOTION_RC" >> "$OUT/provenance.txt"
echo "finished_local: $(date '+%Y-%m-%d %H:%M:%S %Z')" >> "$OUT/provenance.txt"
ls -la "$OUT" "$OUT/bag"
exit $MOTION_RC
