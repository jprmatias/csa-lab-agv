#!/usr/bin/env bash
# Retry a failed Nav2 bringup before the operator starts the factory executor.
set -euo pipefail

if (( $# < 2 || $# > 4 )) || [[ ! $1 =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: bash $0 AGVS WP03_LAYOUT [LOG_DIRECTORY] [dwb|rpp|mppi]" >&2
    exit 2
fi
fleet=$1
controller=${4:-dwb}
if (( fleet > 20 )) || [[ ! $controller =~ ^(dwb|rpp|mppi)$ ]]; then
    echo 'Expected 1..20 AGVs and controller dwb, rpp or mppi' >&2; exit 2
fi
# Composable-node loads time out when stacks start too close together under load (N>=15).
if (( fleet >= 8 )); then default_delay=10.0; else default_delay=4.0; fi
nav_delay=${CSA_NAV2_START_DELAY:-$default_delay}
layout=$(realpath "$2")
logs=${3:-"log/wp08_nav2/$(date +%Y%m%d_%H%M%S)_$$"}
deadline_seconds=${CSA_NAV2_START_TIMEOUT:-$((fleet * 12 + 240))}
if [[ ! $deadline_seconds =~ ^[1-9][0-9]{0,3}$ ]]; then
    echo 'CSA_NAV2_START_TIMEOUT must be a positive number of seconds' >&2
    exit 2
fi
mkdir -p "$logs"
# P6: CSA_NAV2_BRINGUP=csa loads the project bringup without unused Nav2 servers; anything else = upstream bringup.
bringup_args=()
if [[ ${CSA_NAV2_BRINGUP:-full} == csa ]]; then
    bringup_args=("csa_bringup:=true" "exclude:=${CSA_NAV2_EXCLUDE:-smoother_server,waypoint_follower,following_server}")
fi

launch_pid=''

stop_launch() {
    if [[ -n $launch_pid ]]; then
        kill -INT -- "-$launch_pid" 2>/dev/null || true
        for (( seconds=0; seconds<4; seconds++ )); do
            if ! kill -0 -- "-$launch_pid" 2>/dev/null; then break; fi
            sleep 1
        done
        kill -KILL -- "-$launch_pid" 2>/dev/null || true
        wait "$launch_pid" 2>/dev/null || true
        launch_pid=''
    fi
}
trap stop_launch EXIT
trap 'exit 130' INT TERM

# Sequential per-robot bring-up (default for >= 8 AGVs): starting all stacks together overloads the host
# (load avg ~40 on 8 vCPU), which caused composable-node load timeouts, container segfaults and 12 s lifecycle
# heartbeat losses. One robot at a time, each with its own retries, instead of relaunching the whole fleet.
if (( ${CSA_NAV2_SEQUENTIAL:-$(( fleet >= 8 ? 1 : 0 ))} )); then
    per_robot_timeout=${CSA_NAV2_ROBOT_TIMEOUT:-300}
    settle=${CSA_NAV2_SETTLE:-6}
    max_tries=${CSA_NAV2_ROBOT_TRIES:-3}
    declare -A robot_pid
    stop_group() {
        local pid=$1
        kill -INT -- "-$pid" 2>/dev/null || true
        for (( t=0; t<5; t++ )); do kill -0 -- "-$pid" 2>/dev/null || break; sleep 1; done
        kill -KILL -- "-$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    }
    stop_all() { for k in "${!robot_pid[@]}"; do stop_group "${robot_pid[$k]}"; done; }
    trap stop_all EXIT
    trap 'exit 130' INT TERM
    # P10 (optional, CSA_NAV2_BATCH=K>1): the FIRST attempt of K robots runs concurrently; every robot that does not
    # report active (died, timeout) falls through to the normal one-at-a-time loop below with its own retries.
    batch=${CSA_NAV2_BATCH:-1}
    declare -A batch_done
    if (( batch > 1 )); then
        for (( first=1; first<=fleet; first+=batch )); do
            declare -A bpid=() blog=()
            for (( k=first; k<first+batch && k<=fleet; k++ )); do
                printf -v name 'agv_%02d' "$k"
                blog[$k]="$logs/$name-batch-1.log"; : >"${blog[$k]}"
                setsid ros2 launch core_sim multi_agv_nav_jetty.launch.py "num_agvs:=$fleet" "agv_ids:=$k" \
                    "layout_dir:=$layout" "controller:=$controller" "nav_delay:=0" \
                    "conflict_pause:=${CSA_CONFLICT_PAUSE:-true}" "conflict_pause_tree:=${CSA_CONFLICT_PAUSE_TREE:-minimal}" \
                    "${bringup_args[@]}" >"${blog[$k]}" 2>&1 &
                bpid[$k]=$!
            done
            deadline=$((SECONDS + per_robot_timeout)); pending=${#bpid[@]}
            while (( pending > 0 && SECONDS < deadline )); do
                pending=0
                for k in "${!bpid[@]}"; do
                    printf -v name 'agv_%02d' "$k"
                    [[ -n ${batch_done[$k]:-} ]] && continue
                    if grep -q "$name.lifecycle_manager_nav2.*Managed nodes are active" "${blog[$k]}"; then
                        batch_done[$k]=1; robot_pid[$k]=${bpid[$k]}
                        echo "[NAV2-ROBOT] $name active (batch try 1, ${SECONDS}s)"
                    elif ! kill -0 "${bpid[$k]}" 2>/dev/null || grep -q 'process has died' "${blog[$k]}"; then
                        batch_done[$k]=0
                    else pending=$((pending+1)); fi
                done
                sleep 1
            done
            for k in "${!bpid[@]}"; do
                if [[ ${batch_done[$k]:-} != 1 ]]; then
                    printf -v name 'agv_%02d' "$k"
                    echo "[NAV2-ROBOT-FAIL] $name batch try 1 (log ${blog[$k]}); will retry sequentially" >&2
                    stop_group "${bpid[$k]}"; batch_done[$k]=0
                fi
            done
            unset bpid blog
            sleep "$settle"
        done
    fi
    for (( k=1; k<=fleet; k++ )); do
        printf -v name 'agv_%02d' "$k"
        ok=0
        if [[ ${batch_done[$k]:-} == 1 ]]; then continue; fi
        for (( try=1; try<=max_tries; try++ )); do
            log="$logs/$name-attempt-$try.log"
            : >"$log"
            setsid ros2 launch core_sim multi_agv_nav_jetty.launch.py "num_agvs:=$fleet" "agv_ids:=$k" \
                "layout_dir:=$layout" "controller:=$controller" "nav_delay:=0" \
                "conflict_pause:=${CSA_CONFLICT_PAUSE:-true}" "conflict_pause_tree:=${CSA_CONFLICT_PAUSE_TREE:-minimal}" \
                "${bringup_args[@]}" >"$log" 2>&1 &
            pid=$!
            deadline=$((SECONDS + per_robot_timeout))
            while (( SECONDS < deadline )) && kill -0 "$pid" 2>/dev/null; do
                if grep -q "$name.lifecycle_manager_nav2.*Managed nodes are active" "$log"; then ok=1; break; fi
                if grep -q 'process has died' "$log"; then break; fi
                sleep 1
            done
            if (( ok )); then
                robot_pid[$k]=$pid
                echo "[NAV2-ROBOT] $name active (try $try, ${SECONDS}s)"
                break
            fi
            echo "[NAV2-ROBOT-FAIL] $name try $try (log $log)" >&2
            stop_group "$pid"
        done
        if (( ! ok )); then echo "[NAV2-START-FAIL] $name never became active" >&2; exit 1; fi
        sleep "$settle"
    done
    echo "[FLEET-READY] $fleet lifecycle managers active"
    wait
    exit $?
fi

for attempt in 1 2; do
    log="$logs/attempt-$attempt.log"
    : >"$log"
    missing=()
    if (( attempt == 2 )); then nav_delay=$(python3 -c "print($nav_delay + 3.0)"); fi
    setsid ros2 launch core_sim multi_agv_nav_jetty.launch.py "num_agvs:=$fleet" \
        "layout_dir:=$layout" "controller:=$controller" "nav_delay:=$nav_delay" \
        "conflict_pause:=${CSA_CONFLICT_PAUSE:-true}" "conflict_pause_tree:=${CSA_CONFLICT_PAUSE_TREE:-minimal}" \
        "${bringup_args[@]}" >"$log" 2>&1 &
    launch_pid=$!
    echo "[NAV2-START] attempt $attempt, controller=$controller, AGVs=$fleet, log $log"
    deadline=$((SECONDS + deadline_seconds))
    while (( SECONDS < deadline )) && kill -0 "$launch_pid" 2>/dev/null; do
        if grep -q 'process has died' "$log"; then break; fi
        missing=()
        for (( index=1; index<=fleet; index++ )); do
            printf -v name 'agv_%02d' "$index"
            if ! grep -q "$name.lifecycle_manager_nav2.*Managed nodes are active" "$log"; then
                missing+=("$name")
            fi
        done
        if (( ${#missing[@]} == 0 )); then
            echo "[FLEET-READY] $fleet lifecycle managers active"
            tail --pid="$launch_pid" -n 0 -f "$log" &
            wait "$launch_pid"
            exit $?
        fi
        sleep 1
    done
    echo "[NAV2-START-FAIL] attempt $attempt, inactive: ${missing[*]:-unknown}; $log" >&2
    stop_launch
done

exit 1
