#!/bin/bash
# Diagnostic launcher: headless empty world, spawn burger, bridge, run diag, clean up.
source /opt/ros/jazzy/setup.bash
source ${HOME}/ros2_ws/install/setup.bash
export TURTLEBOT3_MODEL=burger
D=${HOME}/ros2_ws/scripts/diag_cmd_path
mkdir -p $D
SHARE=$(ros2 pkg prefix turtlebot3_gazebo)/share/turtlebot3_gazebo
export GZ_SIM_RESOURCE_PATH=$SHARE/models:$GZ_SIM_RESOURCE_PATH
setsid gz sim -r -s -v2 --headless-rendering $SHARE/worlds/empty_world.world > $D/gz.log 2>&1 < /dev/null &
GZPID=$!
sleep 6
ros2 run ros_gz_sim create -name burger -file $SHARE/models/turtlebot3_burger/model.sdf -x 0 -y 0 -z 0.01 > $D/spawn.log 2>&1
setsid ros2 run ros_gz_bridge parameter_bridge --ros-args -p config_file:=$SHARE/params/turtlebot3_burger_bridge.yaml > $D/bridge.log 2>&1 < /dev/null &
sleep 5
echo "=== topics ==="; ros2 topic list -t
echo "=== gz topics ==="; gz topic -l | grep -E 'cmd|enable|odom'
timeout 60 python3 ${HOME}/ros2_ws/scripts/diag_cmd_path.py $D/gz_cmd_vel_echo.txt
echo "=== gz cmd echo (nonzero) ==="; grep -n -A8 'linear' $D/gz_cmd_vel_echo.txt | head -40; wc -l $D/gz_cmd_vel_echo.txt
echo "=== cleanup ==="
kill -INT -- -$GZPID 2>/dev/null
pkill -INT -f 'parameter_bridge' 2>/dev/null
sleep 4
pkill -TERM -f 'gz sim' 2>/dev/null; pkill -TERM -f 'parameter_bridge' 2>/dev/null
sleep 2
ps -eo pid,cmd | grep -E 'gz sim|parameter_bridge|ruby' | grep -v grep
echo "=== gz.log tail ==="; tail -15 $D/gz.log
echo "=== bridge.log ==="; cat $D/bridge.log | head -30
