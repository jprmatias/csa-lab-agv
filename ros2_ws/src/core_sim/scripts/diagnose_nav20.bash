#!/usr/bin/env bash
# Read-only process and ROS checks; intentionally does not kill WSL tasks.
set -u
printf '\n--- Running CSA / Gazebo / Nav2 processes ---\n'
pgrep -af 'gz-sim-main|component_container|run_factory_v2.py|parameter_bridge|ros2 launch|start_wp08_nav2' || true
printf '\n--- Total containers ---\n'
pgrep -fc '/opt/ros/lyrical/lib/rclcpp_components/component_container' || true
printf '\n--- ROS2 nodes ---\n'
if command -v ros2 >/dev/null 2>&1; then
  timeout 12 ros2 node list 2>&1 | grep -E '(agv_[0-9]+/(controller_server|bt_navigator|amcl|collision_monitor))' | sort || true
fi
printf '\n--- Gazebo statistics ---\n'
if command -v gz >/dev/null 2>&1; then
  timeout 8 gz topic -e -t /world/csa_factory/stats 2>/dev/null | grep -m 1 real_time_factor || true
fi
printf '\n--- Host memory ---\n'
free -h
