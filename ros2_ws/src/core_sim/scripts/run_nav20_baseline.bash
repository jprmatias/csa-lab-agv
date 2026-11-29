#!/usr/bin/env bash
# Controlled CSA navigation-only run: one Gazebo, one spawn launcher, one Nav2 fleet.
# Usage: bash src/core_sim/scripts/run_nav20_baseline.bash 20 headless
set -Eeuo pipefail
fleet=${1:-5}
view=${2:-headless}
layout=${CSA_LAYOUT:-layouts/wp03}
stage_timeout=${CSA_STAGE_TIMEOUT:-1500}
stages=${CSA_STAGES:-ab}
if [[ ! $fleet =~ ^([1-9]|1[0-9]|20)$ ]] || [[ ! $view =~ ^(headless|gui)$ ]]; then
  echo 'Usage: bash src/core_sim/scripts/run_nav20_baseline.bash N(1..20) {headless|gui}' >&2
  exit 2
fi
if [[ ! -f $layout/spawns.yaml || ! -f src/core_sim/scripts/test_fleet_navigation.py ]]; then
  echo 'Run this script from the ROS2 workspace root (ros2_ws/).' >&2
  exit 2
fi
# ---------------------------------------------------------------------------------------------------------------
# Performance profile (NAV20 performance implementation). Every switch can be set individually; CSA_PROFILE=baseline
# restores the frozen pre-optimization behavior (no pinning, no cap, 1 ms world step, MT LCR executor, in-process
# contact monitor, 0.25 s bonds, full Nav2 bringup, 6 s settle, fixed spawn sleep).
profile=${CSA_PROFILE:-optimized}
if [[ $profile == baseline ]]; then d_pin=0; d_rtf=off; d_step=''; d_lcr=multi; d_contact=0; d_bond=''; d_imu=0
  d_settle=6; d_spawn=3.0; d_poll=0; d_bringup=full; d_perf=0; d_lean=0; d_harness=default
elif [[ $profile == optimized ]]; then d_pin=1; d_rtf=auto; d_step=0.001; d_lcr=events; d_contact=1; d_bond=1.0; d_imu=1
  d_settle=2; d_spawn=1.5; d_poll=1; d_bringup=csa; d_perf=1; d_lean=1; d_harness=events
else echo '[FAIL] CSA_PROFILE must be baseline or optimized' >&2; exit 2; fi
export CSA_PROFILE=$profile
export CSA_PIN=${CSA_PIN:-$d_pin}                       # 1: gz-sim on dedicated vCPUs, ROS side on the rest
export CSA_RTF_MODE=${CSA_RTF_MODE:-$d_rtf}             # auto (governor) | fixed (CSA_RTF_CAP) | off (world.sdf pacing)
export CSA_PHYS_STEP=${CSA_PHYS_STEP-$d_step}           # '' = leave world.sdf (0.001); 0.002 = 2 ms step
export CSA_RTF_CAP=${CSA_RTF_CAP:-0.25}                 # initial/fixed cap; CSA_RTF_MAX / CSA_RTF_MIN bound the governor
export CSA_RTF_MAX=${CSA_RTF_MAX:-0.60}
export CSA_RTF_MIN=${CSA_RTF_MIN:-0.06}
export CSA_LCR_EXECUTOR=${CSA_LCR_EXECUTOR:-$d_lcr}     # events | single | multi
export CSA_LCR_LEAN=${CSA_LCR_LEAN:-$d_lean}            # 1: LCR without the unused docking action clients
export CSA_HARNESS_EXECUTOR=${CSA_HARNESS_EXECUTOR:-$d_harness}  # events | default (acceptance harness spin)
export CSA_CONTACT_PROC=${CSA_CONTACT_PROC:-$d_contact} # 1: contact monitor in its own process
export CSA_BOND_HEARTBEAT=${CSA_BOND_HEARTBEAT-$d_bond} # '' = Nav2 default 0.25 s
export CSA_IMU_LAZY=${CSA_IMU_LAZY:-$d_imu}
export CSA_TRUTH_THROTTLE=${CSA_TRUTH_THROTTLE:-$d_contact}
export CSA_NAV2_SETTLE=${CSA_NAV2_SETTLE:-$d_settle}
spawn_delay=${CSA_SPAWN_DELAY:-$d_spawn}
spawn_poll=${CSA_SPAWN_POLL:-$d_poll}
export CSA_NAV2_BRINGUP=${CSA_NAV2_BRINGUP:-$d_bringup} # full | csa (project bringup without unused servers)
export CSA_DDS_SHM=${CSA_DDS_SHM:-0}                    # 1: Fast DDS shared memory with watchdog/fallback (P7, optional)
perf_on=${CSA_PERF:-$d_perf}
total_cpus=$(nproc --all)
if [[ ${CSA_PIN} == 1 ]]; then
  if (( total_cpus >= 12 )); then default_gz=2; else default_gz=1; fi
  gz_n=${CSA_GZ_NCPUS:-$default_gz}
  if (( total_cpus <= gz_n )); then echo '[FAIL] Not enough vCPUs to pin Gazebo separately; use CSA_PIN=0' >&2; exit 2; fi
  gz_cpus=${CSA_GZ_CPUS:-0-$((gz_n-1))}
  ros_cpus=${CSA_ROS_CPUS:-$gz_n-$((total_cpus-1))}
  # Re-exec once so every process of this run (launches, harness, LCR, samplers) inherits the ROS cpuset.
  if [[ -z ${CSA_PINNED_ONCE:-} ]]; then export CSA_PINNED_ONCE=1; exec taskset -c "$ros_cpus" bash "$0" "$@"; fi
  gz_pin=(taskset -c "$gz_cpus")
else
  gz_cpus=''; ros_cpus=''; gz_pin=()
fi
# P7 (optional): Fast DDS shared memory only for this run; the caller's ~/.bashrc is never modified.
if [[ ${CSA_DDS_SHM} == 1 ]]; then
  export FASTDDS_BUILTIN_TRANSPORTS=DEFAULT ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
  fastdds shm clean >/dev/null 2>&1 || true
fi
# Caller may have an Ubuntu WSL terminal without ROS sourced.
set +u
source /opt/ros/lyrical/setup.bash
source install/setup.bash
set -u
if [[ ${CSA_DDS_SHM} == 1 ]]; then
  # Watchdog: the earlier SHM hang was in participant creation (SharedMemTransport::OpenInputChannel). Probe three times
  # with a hard timeout; any failure restores the UDPv4-only transport for THIS run and says so.
  shm_ok=1
  for probe in 1 2 3; do
    if ! timeout 25 python3 -B -c "import rclpy; rclpy.init(); n=rclpy.create_node('csa_shm_probe'); p=n.create_publisher(__import__('std_msgs.msg',fromlist=['String']).String,'/csa_shm_probe',10); s=n.create_subscription(__import__('std_msgs.msg',fromlist=['String']).String,'/csa_shm_probe',lambda m:None,10); rclpy.spin_once(n,timeout_sec=1.0); n.destroy_node(); rclpy.shutdown()" >/dev/null 2>&1; then shm_ok=0; break; fi
  done
  if [[ $shm_ok != 1 ]]; then
    echo '[WARN] Fast DDS shared-memory probe failed/hung: falling back to UDPv4 for this run' >&2
    export FASTDDS_BUILTIN_TRANSPORTS=UDPv4 ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET CSA_DDS_SHM=0
    fastdds shm clean >/dev/null 2>&1 || true
  else echo '[CSA] Fast DDS shared memory probe OK (3/3)'; fi
fi
if [[ $layout == layouts/wp03 ]]; then
  python3 src/core_sim/scripts/preflight_nav20.py --layout-dir layouts/wp03 --core-dir src/core_sim
fi
# No stale runs or per-run Nav2 parameter dirs (they distort RTF and can hold ports/partitions).
if pgrep -f '^[^ ]*(component_container|parameter_bridge|gz-sim|/ros2 launch core_sim)' >/dev/null; then
  echo '[FAIL] Leftover simulation processes exist; clean them first.' >&2; exit 1
fi
rm -rf /tmp/csa_multi_nav2_* 2>/dev/null || true
logs="log/csa_navigation/stack_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$logs"
export CSA_NAV_RUN_TOKEN="$(cat /proc/sys/kernel/random/uuid)"
export ROS_DOMAIN_ID=${CSA_NAV_DOMAIN_ID:-$((40 + $$ % 150))}
export GZ_PARTITION="csa_nav_$CSA_NAV_RUN_TOKEN"
export ROS_LOG_DIR="$PWD/$logs/ros"
export PYTHONUNBUFFERED=1
printf 'ROS_DOMAIN_ID=%s\nGZ_PARTITION=%s\nCSA_NAV_RUN_TOKEN=%s\n' \
  "$ROS_DOMAIN_ID" "$GZ_PARTITION" "$CSA_NAV_RUN_TOKEN" >"$logs/environment.txt"
{
  echo "date=$(date -Is)"; echo "fleet=$fleet view=$view layout=$layout stages=$stages stage_timeout=$stage_timeout"
  echo "nproc=$total_cpus gz_cpus=${gz_cpus:-all} ros_cpus=${ros_cpus:-all} spawn_delay=$spawn_delay spawn_poll=$spawn_poll perf=$perf_on"
  env | grep -E '^(CSA_|FASTDDS|RMW|ROS_AUTOMATIC|ROS_LOCALHOST|GALLIUM|MESA_D3D12|OPENBLAS|OMP_)' | sort
  echo "world_max_step_size=$(grep -m1 -o '<max_step_size>[^<]*' "$layout/world.sdf" | cut -d'>' -f2)"
  echo "wsl_kernel=$(uname -r)"; free -m | awk '/Mem|Swap/ {print "free_"$1" total="$2" used="$3}'
  (cd src/core_sim && md5sum config/nav2_safety_params.yaml config/physical_dock_safety.yaml config/nav2_dwb_baseline.yaml \
     config/cm_polygon_freeze.json config/behavior_trees/*.xml scripts/local_conflict_resolver.py scripts/conflict_resolution.py \
     scripts/test_fleet_navigation.py scripts/gazebo_contacts.py launch/*.py "$(realpath "$OLDPWD/$layout" 2>/dev/null || echo "$layout")"/world.sdf 2>/dev/null || true) | sed 's/^/md5 /'
} >>"$logs/environment.txt" 2>&1
sampler_pid=''; governor_pid=''
mark() { printf '%s %s\n' "$1" "$((SECONDS-${t_start:-0}))" >>"$logs/perf/timeline.txt"; }
mkdir -p "$logs/perf"; t_start=$SECONDS
gazebo_pid='' ; spawn_pid='' ; nav_pid='' ; acceptance_pid='' ; resolver_pid=''
# NAV20 LCR: resolver on by default for fleet runs; off by default when a custom acceptance command is given.
if [[ -n ${CSA_ACCEPTANCE_CMD:-} ]]; then resolver_default=0; else resolver_default=1; fi
use_resolver=${CSA_CONFLICT_RESOLVER:-$resolver_default}
stop_group() {
  local pid=$1
  if [[ -n $pid ]]; then
    kill -INT -- "-$pid" 2>/dev/null || true
    sleep 2
    kill -TERM -- "-$pid" 2>/dev/null || true
    sleep 1
    kill -KILL -- "-$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  fi
}
stop_resolver() {
  # SIGINT first: the resolver resumes a held robot only if it is provably safe, otherwise cancels its goal.
  if [[ -n $resolver_pid ]] && kill -0 "$resolver_pid" 2>/dev/null; then
    kill -INT -- "-$resolver_pid" 2>/dev/null || true
    for ((t=0; t<20; t++)); do kill -0 "$resolver_pid" 2>/dev/null || break; sleep 1; done
  fi
  stop_group "$resolver_pid"
}
cleanup() {
  local status=$?
  trap - EXIT INT TERM
  printf '\n[CSA] Closing this run and its child process groups...\n'
  stop_group "$acceptance_pid"
  stop_resolver
  [[ -n $governor_pid ]] && kill -TERM "$governor_pid" 2>/dev/null || true
  [[ -n $sampler_pid ]] && kill -TERM "$sampler_pid" 2>/dev/null || true
  stop_group "$nav_pid"
  stop_group "$spawn_pid"
  stop_group "$gazebo_pid"
  python3 src/core_sim/scripts/cleanup_navigation_run.py "$CSA_NAV_RUN_TOKEN" \
    >"$logs/cleanup.log" 2>&1 || status=1
  echo "$status" >"$logs/exit_code"
  mark end
  [[ ${CSA_DDS_SHM} == 1 ]] && fastdds shm clean >/dev/null 2>&1 || true
  python3 -B src/core_sim/scripts/perf_summary.py "$logs" >"$logs/perf/summary.txt" 2>&1 || true
  echo "[CSA] Logs: $logs"
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

if [[ $view == headless ]]; then headless=true; else headless=false; fi
setsid "${gz_pin[@]}" ros2 launch core_sim factory_jetty.launch.py "layout_dir:=$(realpath "$layout")" "headless:=$headless" >"$logs/gazebo.log" 2>&1 &
gazebo_pid=$!
echo '[CSA] Starting Gazebo...'
ready=false
for ((t=0; t<100; t+=2)); do
  if ! kill -0 "$gazebo_pid" 2>/dev/null; then break; fi
  if timeout 3 gz service -l 2>/dev/null | grep -q '/world/csa_factory/control'; then ready=true; break; fi
  sleep 2
done
if [[ $ready != true ]]; then
  echo '[FAIL] Gazebo world did not start. Check gazebo.log' >&2; exit 1
fi

mark gazebo_ready
# Physics step / RTF pacing: the supported gz-sim service (verified: sim time per wall time follows the cap).
mkdir -p "$logs/perf"
if [[ $CSA_RTF_MODE != off || -n $CSA_PHYS_STEP ]]; then
  gov_mode=$CSA_RTF_MODE; [[ $gov_mode == off ]] && gov_mode=fixed
  gov_cap=$CSA_RTF_CAP; [[ $CSA_RTF_MODE == off ]] && gov_cap=1.0
  setsid python3 -B src/core_sim/scripts/rtf_governor.py --mode "$gov_mode" --step "${CSA_PHYS_STEP:-0.001}" --cap "$gov_cap" \
    --min "$CSA_RTF_MIN" --max "$CSA_RTF_MAX" --ros-cpus "${ros_cpus}" --nav2-logs "$logs/nav2" \
    --log "$logs/perf/rtf_governor.jsonl" >"$logs/perf/rtf_governor.out" 2>&1 &
  governor_pid=$!
  if [[ $gov_mode == fixed ]]; then wait "$governor_pid" || echo '[WARN] set_physics call failed; see perf/rtf_governor.out' >&2; governor_pid=''; fi
  echo "[CSA] physics: step=${CSA_PHYS_STEP:-world.sdf} rtf_mode=$CSA_RTF_MODE cap=$gov_cap"
fi
if [[ $perf_on == 1 ]]; then
  setsid python3 -B src/core_sim/scripts/perf_sampler.py --out "$logs/perf/perf.jsonl" --ros-cpus "${ros_cpus}" >"$logs/perf/sampler.out" 2>&1 &
  sampler_pid=$!
fi

setsid ros2 launch core_sim multi_agv_jetty.launch.py "num_agvs:=$fleet" "spawn_delay:=$spawn_delay" "layout_dir:=$(realpath "$layout")" >"$logs/spawn.log" 2>&1 &
spawn_pid=$!
echo "[CSA] Spawning $fleet robots..."
if [[ $spawn_poll == 1 ]]; then
  # Readiness-based: wait for every robot's 'Entity creation successful' (hard limit = the old fixed sleep + 60 s).
  limit=$((3*fleet+70))
  for ((t=0; t<limit; t++)); do
    kill -0 "$spawn_pid" 2>/dev/null || break
    [[ $(grep -c 'Entity creation successful' "$logs/spawn.log" 2>/dev/null || true) -ge $fleet ]] && break
    sleep 1
  done
  sleep 5   # let the last bridge settle
else
  # Staggered spawn launch schedules a robot at 2 + 3*(N-1) seconds.
  sleep "$((3*fleet+10))"
fi
mark spawn_done
if ! kill -0 "$spawn_pid" 2>/dev/null; then
  echo '[FAIL] Spawn launcher ended early. Check spawn.log' >&2; exit 1
fi
if grep -Ei '(process has died|failed to spawn)' "$logs/spawn.log"; then
  echo '[FAIL] Robot spawn errors. Check spawn.log' >&2; exit 1
fi

setsid bash src/core_sim/scripts/start_wp08_nav2.bash "$fleet" "$layout" "$logs/nav2" dwb >"$logs/nav2-start.log" 2>&1 &
nav_pid=$!
echo '[CSA] Starting Nav2 DWB fleet; monitoring readiness...'
ready=false
nav_start_timeout=${CSA_NAV2_START_TIMEOUT:-$((fleet * 35 + 300))}
for ((t=0; t<2*nav_start_timeout+20; t+=3)); do
  if ! kill -0 "$nav_pid" 2>/dev/null; then break; fi
  if [[ -f "$logs/nav2-start.log" ]] && grep -q "\[FLEET-READY\] $fleet " "$logs/nav2-start.log"; then ready=true; break; fi
  sleep 3
done
if [[ $ready != true ]]; then
  echo '[FAIL] Nav2 did not reach fleet-ready. Check nav2-start.log and nav2/attempt logs' >&2
  exit 1
fi
mark nav2_fleet_ready

if [[ $use_resolver == 1 ]]; then
  # shellcheck disable=SC2086
  setsid python3 -B src/core_sim/scripts/local_conflict_resolver.py --agvs "$fleet" --layout-dir "$layout" \
    --report "$logs/lcr_report.json" --events-file "$logs/lcr_events.jsonl" --state-file "$logs/lcr_state.json" \
    --trace-file "$logs/lcr_trace.jsonl" \
    ${CSA_RESOLVER_ARGS:-} >"$logs/conflict_resolver.log" 2>&1 &
  resolver_pid=$!
  echo '[CSA] Starting Local Conflict Resolver...'
  rready=false
  for ((t=0; t<180; t+=2)); do
    if ! kill -0 "$resolver_pid" 2>/dev/null; then break; fi
    if grep -q '\[RESOLVER\] ready' "$logs/conflict_resolver.log"; then rready=true; break; fi
    sleep 2
  done
  if [[ $rready != true ]]; then
    echo '[FAIL] Conflict resolver did not become ready. Check conflict_resolver.log' >&2; exit 1
  fi
  echo '[CSA] Resolver ready'
else
  echo '[CSA] Local Conflict Resolver DISABLED (CSA_CONFLICT_RESOLVER=0)'
fi
mark resolver_ready_first_goal
echo "[CSA] Ready: running $fleet-AGV navigation acceptance test"
set +e
if [[ -n ${CSA_ACCEPTANCE_CMD:-} ]]; then
  # Short gates (S1..S5): custom acceptance command instead of the fleet test. It sees the same env plus:
  export CSA_RUN_LOGS="$PWD/$logs" CSA_FLEET="$fleet" CSA_LAYOUT_DIR="$layout"
  setsid bash -c "$CSA_ACCEPTANCE_CMD" >"$logs/acceptance.log" 2>&1 &
else
  setsid python3 -B src/core_sim/scripts/test_fleet_navigation.py --agvs "$fleet" \
    --layout-dir "$layout" --stages "$stages" --timeout "$stage_timeout" --startup-timeout 300 \
    --observe-contacts --report-dir "$logs/reports" >"$logs/acceptance.log" 2>&1 &
fi
acceptance_pid=$!
# Watchdog: if the resolver dies while robots are held, cancel their goals (never resume) and fail the run.
held_since=''
while kill -0 "$acceptance_pid" 2>/dev/null; do
  if [[ -n $resolver_pid ]] && ! kill -0 "$resolver_pid" 2>/dev/null; then
    echo '[CSA] RESOLVER DIED during the run: cancelling held goals (no resume) and marking the run invalid' >&2
    touch "$logs/RESOLVER_DIED"
    python3 -B src/core_sim/scripts/lcr_failsafe.py "$logs/lcr_state.json" >"$logs/lcr_failsafe.log" 2>&1 || true
    sleep 15   # let the acceptance harness record the CANCELED outcomes
    kill -INT -- "-$acceptance_pid" 2>/dev/null || true
    wait "$acceptance_pid" 2>/dev/null || true
    status=3
    break
  fi
  # Test hook for gate S4 only: SIGKILL the resolver once a robot has been held for >= 3 s.
  if [[ ${CSA_TEST_KILL_RESOLVER:-0} == 1 && -n $resolver_pid && -f "$logs/lcr_state.json" ]]; then
    if python3 -c "import json,sys; sys.exit(0 if json.load(open('$logs/lcr_state.json')).get('robots') else 1)" 2>/dev/null; then
      held_since=${held_since:-$SECONDS}
      if (( SECONDS - held_since >= 3 )); then kill -9 "$resolver_pid" 2>/dev/null || true; echo '[CSA-TEST] SIGKILL resolver'; fi
    fi
  fi
  sleep 1
done
if [[ -z ${status:-} ]]; then wait "$acceptance_pid"; status=$?; fi
set -e
echo "[CSA] Acceptance process exit code: $status"
exit "$status"
