"""Start independent Nav2 stacks for AGVs already spawned in the CSA Jetty world.

Start factory_jetty.launch.py, then multi_agv_jetty.launch.py, then this file.
This launch DOES NOT spawn robots or restart Gazebo.
"""

import copy
import os
import tempfile
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    GroupAction,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetRemap


def _fix_absolute_robot_topics(value):
    """Make sensor/odometry topic names relative to the AGV namespace."""
    if isinstance(value, dict):
        return {k: _fix_absolute_robot_topics(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_fix_absolute_robot_topics(item) for item in value]
    if isinstance(value, str):
        if value in ('/scan', '/odom', '/imu', '/joint_states'):
            return value[1:]
    return value


def _apply_profile(params, profile):
    """Apply nested parameter overrides without replacing sibling parameters."""
    for key, value in profile.items():
        if isinstance(value, dict):
            _apply_profile(params.setdefault(key, {}), value)
        else:
            params[key] = value


def _actions(context):
    count = int(LaunchConfiguration('num_agvs').perform(context))
    delay = float(LaunchConfiguration('nav_delay').perform(context))
    composition = LaunchConfiguration('use_composition').perform(context)
    controller = LaunchConfiguration('controller').perform(context).strip().lower()
    if controller not in ('auto', 'rpp', 'dwb', 'mppi'):
        raise RuntimeError('controller must be auto, rpp, dwb or mppi')
    if count < 1 or count > 20:
        raise RuntimeError('num_agvs must be between 1 and 20')
    if delay < 0:
        raise RuntimeError('nav_delay must be >= 0')

    ids_text = LaunchConfiguration('agv_ids').perform(context).strip()
    selected = [int(x) for x in ids_text.split(',') if x.strip()] if ids_text else None
    if selected and any(i < 1 or i > count for i in selected):
        raise RuntimeError('agv_ids must be within 1..num_agvs')

    core = Path(get_package_share_directory('core_sim'))
    nav2 = Path(get_package_share_directory('nav2_bringup'))
    tb3 = Path(get_package_share_directory('nav2_minimal_tb3_sim'))

    layout = LaunchConfiguration('layout_dir').perform(context)
    if controller == 'auto':
        controller = 'dwb' if layout else 'mppi'
    if controller in ('rpp', 'dwb') and not layout:
        raise RuntimeError('RPP and DWB profiles require layout_dir')
    poses_file = Path(layout) / 'spawns.yaml' if layout else core / 'config/agv_poses.yaml'
    map_file = Path(layout) / 'map.yaml' if layout else core / 'maps/factory_map.yaml'
    robot_urdf = tb3 / 'urdf' / 'turtlebot3_waffle.urdf'
    nav_params = core / 'config' / 'nav2_safety_params.yaml'
    # P6: project-local bringup without unused Nav2 servers (csa_bringup:=true / CSA_NAV2_BRINGUP=csa); default = upstream.
    csa_bringup = LaunchConfiguration('csa_bringup').perform(context).strip().lower() == 'true'
    nav_launch = (core / 'launch' / 'csa_nav2_bringup.launch.py') if csa_bringup else (nav2 / 'launch' / 'bringup_launch.py')
    for filepath in (poses_file, map_file, robot_urdf, nav_params, nav_launch):
        if not filepath.is_file():
            raise RuntimeError(f'Required file not found: {filepath}')

    poses = yaml.safe_load(poses_file.read_text(encoding='utf-8'))['robots']
    if count > len(poses):
        raise RuntimeError(f'Only {len(poses)} poses defined')

    # Use the version-matched Nav2 parameters from the installed ROS distro,
    # rather than the older Gazebo Classic params included in the initial ZIP.
    installed_params = yaml.safe_load(nav_params.read_text(encoding='utf-8'))
    if not isinstance(installed_params, dict):
        raise RuntimeError('Invalid installed Nav2 parameter file')
    # Preserve the complete MPPI plugin configuration before the docking profile overrides FollowPath.
    mppi_followpath = copy.deepcopy(installed_params['controller_server']['ros__parameters']['FollowPath'])
    if layout:
        profile = yaml.safe_load((core / 'config/physical_dock_safety.yaml').read_text())
        _apply_profile(installed_params, profile)
    if controller == 'dwb':
        dwb_file = core / 'config/nav2_dwb_baseline.yaml'
        if not dwb_file.is_file():
            raise RuntimeError(f'Missing DWB profile: {dwb_file}')
        dwb_profile = yaml.safe_load(dwb_file.read_text(encoding='utf-8'))
        # Use one complete controller plugin specification: do not inherit MPPI/RPP keys.
        installed_params['controller_server']['ros__parameters']['FollowPath'] = (
            dwb_profile['controller_server']['ros__parameters'].pop('FollowPath')
        )
        _apply_profile(installed_params, dwb_profile)
        # NAV20 LCR: BT with PauseResumeController around the navigation subtree. Inert unless the
        # per-robot conflict_pause / conflict_resume services are called by the resolver.
        if LaunchConfiguration('conflict_pause').perform(context).strip().lower() == 'true':
            variant = LaunchConfiguration('conflict_pause_tree').perform(context).strip().lower()
            tree_files = {'minimal': 'navigate_to_pose_w_conflict_pause.xml',
                          'cancel': 'navigate_to_pose_w_conflict_pause_cancel.xml'}
            if variant not in tree_files:
                raise RuntimeError('conflict_pause_tree must be minimal or cancel')
            tree = core / 'config' / 'behavior_trees' / tree_files[variant]
            if not tree.is_file():
                raise RuntimeError(f'Missing conflict-pause behavior tree: {tree}')
            installed_params['bt_navigator']['ros__parameters']['default_nav_to_pose_bt_xml'] = str(tree)
            print(f'[CSA] NAV20 conflict-pause BT ({variant}): {tree}')
    if controller == 'mppi':
        # Replace (not merge) the RPP FollowPath configuration. Preserve other safety overrides.
        mppi_followpath['visualize'] = False
        mppi_followpath['publish_optimal_trajectory'] = False
        mppi_followpath['batch_size'] = 1000  # Initial WSL performance profile; tune after measurement.
        mppi_followpath['vx_max'] = 0.70
        mppi_followpath['vx_min'] = -0.18
        mppi_followpath['wz_max'] = 1.2
        installed_params['controller_server']['ros__parameters']['FollowPath'] = mppi_followpath
    launch_controller = installed_params['controller_server']['ros__parameters']['FollowPath']['plugin']

    # P8: bond heartbeats run on wall-clock timers; a slower heartbeat cuts DDS traffic by 4x. bond_timeout stays 12 s.
    heartbeat = os.environ.get('CSA_BOND_HEARTBEAT', '').strip()
    if heartbeat:
        for section in ('map_server', 'amcl', 'controller_server', 'smoother_server', 'planner_server', 'route_server',
                        'behavior_server', 'bt_navigator', 'waypoint_follower', 'velocity_smoother',
                        'collision_monitor', 'docking_server', 'following_server', 'lifecycle_manager_nav2'):
            installed_params.setdefault(section, {}).setdefault('ros__parameters', {})['bond_heartbeat_period'] = float(heartbeat)
        print(f'[CSA] bond_heartbeat_period={float(heartbeat)} (bond_timeout unchanged)')
    if csa_bringup:
        # NavigateThroughPoses is not used by this project; the project bringup loads only navigate_to_pose.
        installed_params['bt_navigator']['ros__parameters']['navigators'] = ['navigate_to_pose']
        print(f"[CSA] csa_bringup: excluded={LaunchConfiguration('exclude').perform(context)}")
    print(f'[CSA] Nav2 controller={controller}: {launch_controller}')

    urdf_text = robot_urdf.read_text(encoding='utf-8')
    temp_dir = Path(tempfile.mkdtemp(prefix='csa_multi_nav2_'))
    launch_actions = []

    started = 0
    for i, pose in enumerate(poses[:count], start=1):
        if selected is not None and i not in selected:
            continue
        ns = f'agv_{i:02d}'
        params = _fix_absolute_robot_topics(copy.deepcopy(installed_params))
        # AMCL's initial pose is in the map coordinate frame, NOT odometry.
        amcl = params.setdefault('amcl', {}).setdefault('ros__parameters', {})
        amcl['use_sim_time'] = True
        amcl['set_initial_pose'] = True
        amcl['initial_pose'] = {
            'x': float(pose['x']),
            'y': float(pose['y']),
            'z': 0.0,
            'yaw': float(pose.get('yaw', 0.0)),
        }
        amcl['scan_topic'] = 'scan'
        amcl['base_frame_id'] = 'base_footprint'
        amcl['odom_frame_id'] = 'odom'
        amcl['global_frame_id'] = 'map'
        if controller != 'dwb':
            amcl['max_particles'] = 1000
            amcl['min_particles'] = 300

        # The Gazebo -> ROS bridge accepts geometry_msgs/TwistStamped.
        # Explicitly enable stamped velocity commands in Nav2.
        for component in (
            'controller_server', 'velocity_smoother',
            'behavior_server', 'collision_monitor',
        ):
            component_params = params.setdefault(component, {}).setdefault('ros__parameters', {})
            component_params['enable_stamped_cmd_vel'] = True

        params.setdefault('bt_navigator', {}).setdefault('ros__parameters', {})['odom_topic'] = 'odom'
        params.setdefault('controller_server', {}).setdefault('ros__parameters', {})['odom_topic'] = 'odom'
        params.setdefault('velocity_smoother', {}).setdefault('ros__parameters', {})['odom_topic'] = 'odom'

        # All scans must resolve within /agv_XX; also ensure sensors are enabled.
        for cm in ('local_costmap', 'global_costmap'):
            entry = params.get(cm, {}).get(cm, {}).get('ros__parameters', {})
            for plugin in entry.get('plugins', []):
                info = entry.get(plugin, {})
                if isinstance(info, dict) and 'scan' in info:
                    if isinstance(info['scan'], dict):
                        info['scan']['topic'] = 'scan'

        generated_params = temp_dir / f'{ns}_nav2.yaml'
        generated_params.write_text(yaml.safe_dump(params, sort_keys=False), encoding='utf-8')

        # RobotStatePublisher provides base_footprint/base_link/base_scan
        # and wheel transforms. Gazebo provides the dynamic odom->base TF.
        robot_tf = Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            namespace=ns,
            parameters=[{'use_sim_time': True, 'robot_description': urdf_text}],
            remappings=[('/tf', 'tf'), ('/tf_static', 'tf_static')],
            output='screen',
        )
        bringup = IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(nav_launch)),
            launch_arguments={
                'namespace': ns,
                'slam': 'False',
                'map': str(map_file),
                'params_file': str(generated_params),
                'use_sim_time': 'True',
                'autostart': 'True',
                'use_composition': composition,
                'use_keepout_zones': 'False',
                'use_speed_zones': 'False',
                **({'exclude': LaunchConfiguration('exclude').perform(context)} if csa_bringup else {}),
            }.items(),
        )
        remaps = [SetRemap(src='cmd_vel', dst='cmd_vel_nav')] if layout else []
        launch_actions.append(TimerAction(
            period=2.0 + started * delay,
            actions=[GroupAction([
                LogInfo(msg=f'[CSA] Starting Nav2 for {ns}'),
                *remaps,
                robot_tf,
                bringup,
            ], scoped=True)],
        ))
        started += 1
    return launch_actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('num_agvs', default_value='1',
                              description='1..20 AGVs already spawned'),
        DeclareLaunchArgument('nav_delay', default_value='5.0',
                              description='Real-time seconds between Nav2 starts'),
        DeclareLaunchArgument('use_composition', default_value='True',
                              description='Use independent processes if component loading stalls'),
        DeclareLaunchArgument('controller', default_value='auto',
                              description='auto (DWB for WP03), dwb, rpp or mppi'),
        DeclareLaunchArgument('layout_dir', default_value=''),
        DeclareLaunchArgument('agv_ids', default_value='',
                              description='Optional comma list (e.g. "3,7"): start Nav2 only for these AGVs'),
        DeclareLaunchArgument('conflict_pause', default_value='true',
                              description='DWB only: use the BT with PauseResumeController (NAV20 LCR)'),
        DeclareLaunchArgument('conflict_pause_tree', default_value='minimal',
                              description='minimal | cancel (explicit Cancel* nodes in ON_PAUSE)'),
        DeclareLaunchArgument('csa_bringup', default_value='false',
                              description='true: project-local Nav2 bringup without unused servers (see csa_nav2_bringup)'),
        DeclareLaunchArgument('exclude', default_value='smoother_server,waypoint_follower,following_server',
                              description='csa_bringup only: unused navigation servers to leave out'),
        DeclareLaunchArgument('bridge_clock', default_value='false',
                              description='Keep false: the multi-AGV spawn launch provides the one global /clock bridge'),
        # Clock is shared, unlike each robot's /tf, /scan, and /odom.
        OpaqueFunction(function=_clock_bridge),
        OpaqueFunction(function=_actions),
    ])


def _clock_bridge(context):
    should_bridge = LaunchConfiguration('bridge_clock').perform(context).lower()
    if should_bridge not in ('true', 'false'):
        raise RuntimeError('bridge_clock must be true or false')
    if should_bridge == 'false':
        return []
    return [Node(
        package='ros_gz_bridge', executable='parameter_bridge',
        name='csa_clock_bridge',
        arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'],
        output='screen',
    )]
