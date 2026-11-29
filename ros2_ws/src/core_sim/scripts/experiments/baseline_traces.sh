#!/usr/bin/env bash
# Regression gate: 14 deterministic CSA 2D runs; compare the printed events.jsonl hashes with baseline_traces_expected.txt.
# Usage (from scripts/): bash experiments/baseline_traces.sh "$PWD" "$PWD/test_data/csa2d_rh_dynamic.json" /tmp/traces \
#                         | diff - experiments/baseline_traces_expected.txt && echo IDENTICAL
# Runs a fixed matrix of deterministic CSA 2D configurations and prints sha256 of each events.jsonl.
set -u
S="$1"; DYN="$2"; OUT="$3"
mkdir -p "$OUT"
run() {  # name, args...
  local name="$1"; shift
  ( cd "$S" && PYTHONHASHSEED=0 python run_csa2d.py "$@" --out-dir "$OUT/$name" > "$OUT/$name.stdout" 2>&1; echo "$?" > "$OUT/$name.rc" ) &
}
B="--layout wp03_plus --seed 42"
run fifo_dijkstra_15   $B --agvs 15 --products 15 --planner dijkstra
run fifo_dca_15        $B --agvs 15 --products 15 --planner dijkstra_ca
run fifo_aco2a_15      $B --agvs 15 --products 15 --planner aco_2a
run fifo_aco2b_15      $B --agvs 15 --products 15 --planner aco_2b
run rh_dca_15          $B --agvs 15 --products 15 --planner dijkstra_ca --allocator rolling_horizon
run rh_aco2b_15        $B --agvs 15 --products 15 --planner aco_2b --allocator rolling_horizon
run rh_single_10       $B --agvs 10 --products 10 --planner dijkstra_ca --allocator rolling_horizon --allocator-param single_task=true
run mock_seq_5         $B --agvs 5 --products 5 --planner dijkstra --allocator mock_sequence
run wp03_dijkstra_5    --layout wp03 --seed 42 --agvs 5 --products 5 --planner dijkstra
run home_dca_8         $B --agvs 8 --products 8 --planner dijkstra_ca --final-return-home
run nohome_dca_8       $B --agvs 8 --products 8 --planner dijkstra_ca --no-final-return-home
run dyn_fifo_dca_15    $B --agvs 15 --products 20 --interval 8 --planner dijkstra_ca --scenario-events "$DYN"
run dyn_rh_dca_15      $B --agvs 15 --products 20 --interval 8 --planner dijkstra_ca --allocator rolling_horizon --scenario-events "$DYN"
run simpl_nof3_10      $B --agvs 10 --products 10 --planner dijkstra --docking simplified --no-f3 --arrival-jitter 0.5 --shuffle-spawns
wait
for f in $(ls "$OUT" | grep '\.rc$' | sort); do
  n="${f%.rc}"
  h=$(sha256sum "$OUT/$n/events.jsonl" 2>/dev/null | cut -c1-16)
  st=$(head -1 "$OUT/$n.stdout" | cut -d'|' -f1)
  echo "$n rc=$(cat $OUT/$f) events_sha=$h outcome=$st"
done
