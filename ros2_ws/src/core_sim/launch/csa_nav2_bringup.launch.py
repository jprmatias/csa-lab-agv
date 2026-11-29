"""Project-local Nav2 bringup (P6): the installed Lyrical composed bringup minus Nav2 servers this project does not use.

Same container, same parameter handling (RewrittenYaml), same remappings, same plugin names and same lifecycle
ordering as nav2_bringup/launch/{bringup,navigation,localization}_launch.py; only the list of loaded navigation
servers is filtered by `exclude`. Select it with multi_agv_nav_jetty.launch.py csa_bringup:=true; the original full
bringup stays the default and the fallback.

`exclude` is a comma list of navigation servers to leave out. Anything not named here is loaded exactly as upstream:
  smoother_server, route_server, waypoint_follower, docking_server, following_server
(controller, planner, behavior, bt_navigator, velocity_smoother and collision_monitor can not be excluded.)
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import LoadComposableNodes, Node, PushROSNamespace, SetParameter
from launch_ros.descriptions import ComposableNode, ParameterFile
from nav2_common.launch import LaunchConfigAsBool, RewrittenYaml

OPTIONAL = ('smoother_server', 'route_server', 'waypoint_follower', 'docking_server', 'following_server')
# (name, package, plugin, extra remappings) in the upstream lifecycle-manager order.
NAVIGATION = (
    ('controller_server', 'nav2_controller', 'nav2_controller::ControllerServer', True),
    ('smoother_server', 'nav2_smoother', 'nav2_smoother::SmootherServer', False),
    ('planner_server', 'nav2_planner', 'nav2_planner::PlannerServer', False),
    ('route_server', 'nav2_route', 'nav2_route::RouteServer', False),
    ('behavior_server', 'nav2_behaviors', 'behavior_server::BehaviorServer', True),
    ('velocity_smoother', 'nav2_velocity_smoother', 'nav2_velocity_smoother::VelocitySmoother', True),
    ('collision_monitor', 'nav2_collision_monitor', 'nav2_collision_monitor::CollisionMonitor', False),
    ('bt_navigator', 'nav2_bt_navigator', 'nav2_bt_navigator::BtNavigator', False),
    ('waypoint_follower', 'nav2_waypoint_follower', 'nav2_waypoint_follower::WaypointFollower', False),
    ('docking_server', 'opennav_docking', 'opennav_docking::DockingServer', False),
    ('following_server', 'opennav_following', 'opennav_following::FollowingServer', False),
)


def _selected(context):
    excluded = {x.strip() for x in LaunchConfiguration('exclude').perform(context).split(',') if x.strip()}
    unknown = excluded - set(OPTIONAL)
    if unknown:
        raise RuntimeError(f'csa_nav2_bringup: cannot exclude {sorted(unknown)}; optional servers: {OPTIONAL}')
    return [entry for entry in NAVIGATION if entry[0] not in excluded]


def _navigation_and_manager(context):
    namespace = LaunchConfiguration('namespace')
    use_sim_time = LaunchConfigAsBool('use_sim_time')
    autostart = LaunchConfigAsBool('autostart')
    container_name = LaunchConfiguration('container_name')
    remappings = [('/tf', 'tf'), ('/tf_static', 'tf_static')]
    configured_params = ParameterFile(
        RewrittenYaml(
            source_file=LaunchConfiguration('params_file'), root_key=namespace,
            param_rewrites={'autostart': autostart},
            value_rewrites={'KEEPOUT_ZONE_ENABLED': LaunchConfigAsBool('use_keepout_zones'),
                            'SPEED_ZONE_ENABLED': LaunchConfigAsBool('use_speed_zones')},
            convert_types=True),
        allow_substs=True)
    selected = _selected(context)
    descriptions = []
    for name, package, plugin, cmd_vel_nav in selected:
        parameters = [configured_params]
        if name == 'route_server':
            parameters.append({'graph_filepath': LaunchConfiguration('graph')})
        descriptions.append(ComposableNode(
            package=package, plugin=plugin, name=name, parameters=parameters,
            remappings=remappings + ([('cmd_vel', 'cmd_vel_nav')] if cmd_vel_nav else []),
            extra_arguments=[{'use_intra_process_comms': LaunchConfigAsBool('use_intra_process_comms')}]))
    # The lifecycle manager must manage exactly what was loaded (same rule as upstream: localization first).
    from nav2_bringup.localization_launch import get_lifecycle_nodes as localization_nodes
    node_names = [*localization_nodes(context), *[entry[0] for entry in selected]]
    print(f'[CSA] csa_nav2_bringup: lifecycle nodes = {node_names}')
    return [
        GroupAction([
            SetParameter('use_sim_time', use_sim_time),
            PushROSNamespace(namespace=namespace),
            LoadComposableNodes(target_container=(namespace, '/', container_name),
                                composable_node_descriptions=descriptions),
        ]),
        LoadComposableNodes(
            target_container=(namespace, '/', container_name),
            composable_node_descriptions=[ComposableNode(
                package='nav2_lifecycle_manager', plugin='nav2_lifecycle_manager::LifecycleManager',
                name='lifecycle_manager_nav2', namespace=namespace,
                parameters=[configured_params, {'autostart': autostart, 'node_names': node_names,
                                                'use_sim_time': use_sim_time}],
                extra_arguments=[{'use_intra_process_comms': LaunchConfigAsBool('use_intra_process_comms')}])]),
    ]


def generate_launch_description():
    launch_dir = os.path.join(get_package_share_directory('nav2_bringup'), 'launch')
    namespace = LaunchConfiguration('namespace')
    use_sim_time = LaunchConfigAsBool('use_sim_time')
    autostart = LaunchConfigAsBool('autostart')
    container_name = LaunchConfiguration('container_name')
    remappings = [('/tf', 'tf'), ('/tf_static', 'tf_static')]
    configured_params = ParameterFile(
        RewrittenYaml(
            source_file=LaunchConfiguration('params_file'), root_key=namespace, param_rewrites={},
            value_rewrites={'KEEPOUT_ZONE_ENABLED': LaunchConfigAsBool('use_keepout_zones'),
                            'SPEED_ZONE_ENABLED': LaunchConfigAsBool('use_speed_zones')},
            convert_types=True),
        allow_substs=True)
    declared = [
        DeclareLaunchArgument('namespace', default_value=''),
        DeclareLaunchArgument('slam', default_value='False'),
        DeclareLaunchArgument('map', default_value=''),
        DeclareLaunchArgument('graph', default_value=''),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('params_file'),
        DeclareLaunchArgument('autostart', default_value='true'),
        DeclareLaunchArgument('use_composition', default_value='True'),
        DeclareLaunchArgument('use_intra_process_comms', default_value='False'),
        DeclareLaunchArgument('container_name', default_value='nav2_container'),
        DeclareLaunchArgument('use_respawn', default_value='False'),
        DeclareLaunchArgument('log_level', default_value='info'),
        DeclareLaunchArgument('use_localization', default_value='True'),
        DeclareLaunchArgument('serve_static_map', default_value='True'),
        DeclareLaunchArgument('use_keepout_zones', default_value='False'),
        DeclareLaunchArgument('use_speed_zones', default_value='False'),
        DeclareLaunchArgument('exclude', default_value='smoother_server,waypoint_follower,following_server',
                              description='Comma list of unused navigation servers to leave out'),
    ]
    group = GroupAction([
        Node(name=container_name, namespace=namespace, package='rclcpp_components',
             executable='component_container',
             parameters=[configured_params, {'autostart': autostart}],
             arguments=['--isolated', '--executor-type', 'single-threaded', '--ros-args', '--log-level',
                        LaunchConfiguration('log_level')],
             remappings=remappings, output='screen'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(launch_dir, 'localization_launch.py')),
            launch_arguments={
                'namespace': namespace, 'map': LaunchConfiguration('map'), 'use_sim_time': use_sim_time,
                'use_localization': LaunchConfiguration('use_localization'),
                'serve_static_map': LaunchConfiguration('serve_static_map'),
                'params_file': LaunchConfiguration('params_file'),
                'use_composition': LaunchConfiguration('use_composition'),
                'use_intra_process_comms': LaunchConfiguration('use_intra_process_comms'),
                'use_respawn': LaunchConfiguration('use_respawn'), 'container_name': container_name,
            }.items()),
        OpaqueFunction(function=_navigation_and_manager),
    ])
    return LaunchDescription([*declared, group])
