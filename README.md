# CSA – Multi-AGV Factory Simulation

## Project Overview

This project implements a multi-AGV system for autonomous
material transportation in an industrial factory environment.

The main objectives are to study autonomous navigation,
collision avoidance, conflict resolution, traffic coordination,
task allocation, production performance and fleet scalability.

Two simulation environments were developed:

- ROS 2 / Gazebo: physical simulation and navigation.
- CSA 2D: lightweight simulation for experimental evaluation,
  algorithm comparison and scalability studies.

## System Architecture

The system includes:

- Factory Core and production management.
- Task allocation and AGV lifecycle management.
- Global route planning.
- Local navigation and collision avoidance.
- Local Crossing Resolver (LCR).
- Docking and parking management.
- Fleet failure handling and recovery.
- Experimental monitoring and performance evaluation.

## Coordination Algorithms

### Local Crossing Resolver (LCR)

Resolves local conflicts between AGVs and includes mechanisms
for yielding, deadlock recovery and improved fleet reliability.

### Dijkstra

Provides graph-based route planning and serves as a baseline
for evaluating alternative routing strategies.

### Ant Colony Optimization (ACO)

Explores alternative routes using an ant-colony-inspired
optimization approach. Multiple versions were developed
and evaluated throughout the project.

### Rolling Horizon

Provides task allocation and sequencing over a moving
planning horizon, allowing decisions to be updated as
the factory state changes.

## Factory Layouts

| Layout | Home positions |
| --- | ---: |
| WP03 | 8 |
| WP03+ | 16 |
| WP03+ XL | 30 |

WP03+ XL supports fleet scalability experiments with up to
30 AGVs. An exploratory 35-AGV extension is also included
in the final experimental campaign.

## CSA 2D Installation

The 2D simulator is independent of ROS 2 and Gazebo.
Python 3.14 was used during development and testing.

From the repository root:

```bash
python3 -m venv .venv_csa2d
source .venv_csa2d/bin/activate
python -m pip install -r requirements_csa2d.txt
```

## Running the Graphical Interface

```bash
source .venv_csa2d/bin/activate
python ros2_ws/src/core_sim/scripts/run_csa2d_gui.py
```

The graphical interface provides access to simulation
configuration, factory visualization and runtime monitoring.

## Running Headless Simulations

### Baseline configuration

```bash
python ros2_ws/src/core_sim/scripts/run_csa2d.py \
    --layout wp03_plus \
    --agvs 15 \
    --products 10 \
    --planner dijkstra_ca \
    --allocator core_fifo \
    --seed 1 \
    --out-dir results/adhoc/baseline
```

### ACO and Rolling Horizon

```bash
python ros2_ws/src/core_sim/scripts/run_csa2d.py \
    --layout wp03_plus \
    --agvs 15 \
    --products 10 \
    --planner aco_2c \
    --allocator rolling_horizon \
    --lcr-policy v6 \
    --cm-forward-polygon \
    --seed 1 \
    --out-dir results/adhoc/aco_rh
```

### Dynamic production and fleet scalability

```bash
python ros2_ws/src/core_sim/scripts/run_csa2d.py \
    --layout wp03_plus_xl \
    --agvs 30 \
    --planner aco_2c \
    --allocator rolling_horizon \
    --arrival-mode dynamic \
    --demand-profile default \
    --lcr-policy v6 \
    --cm-forward-polygon \
    --seed 1 \
    --out-dir results/adhoc/dynamic30
```

These commands are example configurations, not the complete
experimental protocol used in the final evaluation.

All available options can be displayed using:

```bash
python ros2_ws/src/core_sim/scripts/run_csa2d.py --help
```

## ROS 2 / Gazebo Environment

The physical simulation was developed using ROS 2 Lyrical,
Gazebo and Nav2.

After installing the required ROS 2 and Gazebo dependencies,
the workspace can be built using:

```bash
source /opt/ros/lyrical/setup.bash
cd ros2_ws
colcon build --symlink-install
source install/setup.bash
```

Launch files are available in:

```text
ros2_ws/src/core_sim/launch/
```

Navigation, docking, recovery and fleet validation scripts
are available in:

```text
ros2_ws/src/core_sim/scripts/
```

## Experimental Evaluation

The repository includes experimental scripts and results for:

- ACO routing and congestion-aware planning.
- Rolling Horizon task allocation.
- LCR reliability and recovery.
- Continuous production.
- Dynamic demand.
- Fleet scalability.
- Fleet failure stress tests.
- Graphical interface performance.
- Final comparative validation.

The final campaign scripts are located in:

```text
ros2_ws/src/core_sim/scripts/experiments/
```

### Final campaign

List the runs associated with the five-seed suite:

```bash
python ros2_ws/src/core_sim/scripts/experiments/final_campaign.py five --list
```

Execute the five-seed suite:

```bash
python ros2_ws/src/core_sim/scripts/experiments/final_campaign.py five --jobs 2
```

The number of parallel jobs can be adjusted according
to the available computational resources.

Available campaign suites include gate, five, rest, hm5,
hm25, v35base, v35hm, v35aco2c and iso30.

### Results analysis

```bash
python ros2_ws/src/core_sim/scripts/experiments/final_campaign_analysis.py --seeds 25
```

The final campaign tables and figures are included in:

```text
results/final_campaign/tables/
results/final_campaign/graphs/
results/final_campaign/regression/
results/final_campaign/stress/
```

Selected raw logs and intermediate simulation outputs are
excluded from version control to reduce repository size.
The corresponding experiments may need to be rerun before
performing a complete analysis from raw data.

## Testing

The project includes automated tests for routing,
coordination, allocation, production, recovery, docking,
fleet failure and simulation integration.

To execute the main Python test suite:

```bash
python -m pytest ros2_ws/src/core_sim/scripts/tests -q
```

Some additional integration tests require a running
ROS 2 / Gazebo environment.

## Repository Structure

```text
.
├── README.md
├── requirements_csa2d.txt
├── results/
└── ros2_ws/
    └── src/
        └── core_sim/
            ├── launch/
            └── scripts/
                ├── csa2d/
                ├── experiments/
                ├── test_data/
                └── tests/
```

## Academic Context

Developed as part of the CSA course in the Master's
programme in Robotics and Intelligent Manufacturing
Systems at NOVA School of Science and Technology.
