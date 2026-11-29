#!/usr/bin/env bash
# Gazebo + spawned robots only (no Nav2): short physics-fidelity / contact tests.
# Usage (from ros2_ws/): CSA_PHYS_STEP=0.002 bash src/core_sim/scripts/run_gz_only_test.bash LAYOUT_DIR N OUT_DIR 'COMMAND'
#   COMMAND runs with GZ_PARTITION/ROS_DOMAIN_ID of this private run; env CSA_OUT is OUT_DIR.
# Same pinning/pacing path as run_nav20_baseline.bash: gz-sim on its own vCPUs, set_physics through rtf_governor (fixed cap).
set -Eeuo pipefail
layout=$(realpath "$1"); fleet=$2; out=$3; command=$4
step=${CSA_PHYS_STEP:-0.001}
cap=${CSA_RTF_CAP:-1.0}
mkdir -p "$out"
set +u; source /opt/ros/lyrical/setup.bash; source install/setup.bash; set -u
if pgrep -f '^[^ ]*(component_container|parameter_bridge|gz-sim|/ros2 launch core_sim)' >/dev/null; then
  echo '[FAIL] Leftover simulation processes exist' >&2; exit 1
fi
export CSA_NAV_RUN_TOKEN="$(cat /proc/sys/kernel/random/uuid)" PYTHONUNBUFFERED=1
export ROS_DOMAIN_ID=$((40 + $$ % 150)) GZ_PARTITION="csa_gz_$CSA_NAV_RUN_TOKEN" ROS_LOG_DIR="$out/ros" CSA_OUT="$out"
total=$(nproc --all); if (( total >= 12 )); then gz_pin=(taskset -c 0-1); ros_cpus=2-$((total-1)); else gz_pin=(taskset -c 0); ros_cpus=1-$((total-1)); fi
cleanup() { local s=$?; trap - EXIT INT TERM; python3 src/core_sim/scripts/cleanup_navigation_run.py "$CSA_NAV_RUN_TOKEN" >"$out/cleanup.log" 2>&1 || true; exit "$s"; }
trap cleanup EXIT; trap 'exit 130' INT TERM
setsid "${gz_pin[@]}" ros2 launch core_sim factory_jetty.launch.py "layout_dir:=$layout" headless:=true >"$out/gazebo.log" 2>&1 &
for ((t=0; t<100; t+=2)); do
  timeout 3 gz service -l 2>/dev/null | grep -q '/world/csa_factory/control' && break; sleep 2
done
python3 -B src/core_sim/scripts/rtf_governor.py --mode fixed --step "$step" --cap "$cap" --log "$out/governor.jsonl"
setsid taskset -c "$ros_cpus" ros2 launch core_sim multi_agv_jetty.launch.py "num_agvs:=$fleet" spawn_delay:=1.0 "layout_dir:=$layout" >"$out/spawn.log" 2>&1 &
for ((t=0; t<120; t++)); do
  [[ $(grep -c 'Entity creation successful' "$out/spawn.log" 2>/dev/null || true) -ge $fleet ]] && break; sleep 1
done
sleep 6
echo "[GZ-ONLY] step=$step cap=$cap robots=$fleet; running test"
set +e
taskset -c "$ros_cpus" bash -c "$command" 2>&1 | tee "$out/test.log"
status=${PIPESTATUS[0]}
exit "$status"
