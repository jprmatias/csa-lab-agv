"""Spawn 1..20 TB3 robots into an already running CSA Gazebo Jetty world.

One /clock bridge is shared by the fleet. Individual bridges carry only
robot-specific topics, preventing conflicting /clock publishers.
"""

import os
import tempfile
from pathlib import Path
import xml.etree.ElementTree as ET

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    AppendEnvironmentVariable, DeclareLaunchArgument, LogInfo,
    OpaqueFunction, TimerAction,
)
from launch.substitutions import LaunchConfiguration
from launch.substitutions.command import Command
from launch.substitutions.find_executable import FindExecutable
from launch_ros.actions import Node


def _instrument_waffle(source, output):
    """Match the detectable upper cover to the chassis outline and instrument contacts."""
    xacro = 'http://ros.org/wiki/xacro'
    ET.register_namespace('xacro', xacro)
    tree = ET.parse(source)
    root = tree.getroot()
    root.set('version', '1.9')
    for name in ('cover_visibility', 'lidar_visibility'):
        root.insert(0, ET.Element(f'{{{xacro}}}arg', name=name, default='4294967295'))

    model = root.find('model')
    base = model.find("link[@name='base_link']")
    for kind in ('collision', 'visual'):
        name = 'lidar_height_cover' if kind == 'collision' else 'lidar_height_cover_visual'
        element = ET.SubElement(base, kind, name=name)
        ET.SubElement(element, 'pose').text = '-0.064 0 0.16 0 0 0'
        shape = ET.SubElement(ET.SubElement(element, 'geometry'), 'box')
        ET.SubElement(shape, 'size').text = '0.265 0.265 0.040'
        if kind == 'visual':
            ET.SubElement(element, 'visibility_flags').text = '$(arg cover_visibility)'
            material = ET.SubElement(element, 'material')
            ET.SubElement(material, 'diffuse').text = '0.12 0.33 0.46 1'

    ray = model.find("link/sensor[@type='gpu_lidar']/ray")
    ray.tag = 'lidar'
    ET.SubElement(ray, 'visibility_mask').text = '$(arg lidar_visibility)'
    for link in model.findall('link'):
        for collision in link.findall('collision'):
            name = collision.attrib['name']
            sensor = ET.SubElement(link, 'sensor', type='contact', name=f'{name}_contact')
            ET.SubElement(sensor, 'always_on').text = 'true'
            contact = ET.SubElement(sensor, 'contact')
            ET.SubElement(contact, 'topic').text = (
                f'$(arg namespace)/contacts/{link.attrib["name"]}/{name}'
            )
            ET.SubElement(contact, 'collision').text = name
    tree.write(output, encoding='utf-8')


def _launch_robots(context):
    count = int(LaunchConfiguration('num_agvs').perform(context))
    delay = float(LaunchConfiguration('spawn_delay').perform(context))
    scan_relay_agv = LaunchConfiguration('test_scan_relay_agv').perform(context)
    if not 1 <= count <= 20 or delay < 0:
        raise RuntimeError('num_agvs must be 1..20 and spawn_delay must be non-negative')
    if scan_relay_agv and scan_relay_agv not in {f'agv_{i:02d}' for i in range(1, count + 1)}:
        raise RuntimeError('test_scan_relay_agv must be the namespace of a spawned robot')

    core_dir = Path(get_package_share_directory('core_sim'))
    tb3_dir = Path(get_package_share_directory('nav2_minimal_tb3_sim'))
    robot_sdf = tb3_dir / 'urdf/gz_waffle.sdf.xacro'
    original_bridge_yaml = tb3_dir / 'configs/turtlebot3_waffle_bridge.yaml'
    layout = LaunchConfiguration('layout_dir').perform(context)
    spawns = Path(layout) / 'spawns.yaml' if layout else core_dir / 'config/agv_poses.yaml'
    robot_poses = yaml.safe_load(spawns.read_text())['robots']
    if count > len(robot_poses):
        raise RuntimeError(f'Only {len(robot_poses)} initial poses are available')
    if not robot_sdf.is_file() or not original_bridge_yaml.is_file():
        raise RuntimeError('TB3 Gazebo SDF or bridge configuration is missing')

    bridge_entries = yaml.safe_load(original_bridge_yaml.read_text())
    if not isinstance(bridge_entries, list):
        raise RuntimeError('Expected a list of ros_gz_bridge configurations')
    robot_entries = [
        entry for entry in bridge_entries
        if entry.get('ros_topic_name', entry.get('topic_name', '')) != '/clock'
        and entry.get('gz_topic_name', '') != '/clock'
    ]
    if not robot_entries:
        raise RuntimeError('No robot topics remain after removing /clock')

    temp_dir = Path(tempfile.mkdtemp(prefix='csa_robot_bridges_'))
    if layout:
        for entry in robot_entries:
            if entry.get('topic_name') == 'cmd_vel':
                del entry['topic_name']
                entry['ros_topic_name'] = 'cmd_vel_safe'
                entry['gz_topic_name'] = 'cmd_vel'
        instrumented = temp_dir / 'instrumented_waffle.sdf.xacro'
        _instrument_waffle(robot_sdf, instrumented)
        robot_sdf = instrumented
    # P11: nothing in the stack subscribes to /agv_XX/imu; a lazy bridge entry creates the Gazebo subscription only on demand.
    if os.environ.get('CSA_IMU_LAZY', '0') == '1':
        for entry in robot_entries:
            if entry.get('topic_name', entry.get('ros_topic_name')) == 'imu':
                entry['lazy'] = True
    robots_yaml = temp_dir / 'robot_bridge_without_clock.yaml'
    robots_yaml.write_text(yaml.safe_dump(robot_entries, sort_keys=False))

    # Use the world-specific clock, making Gazebo the single authoritative source.
    clock_yaml = temp_dir / 'factory_clock.yaml'
    clock_yaml.write_text(yaml.safe_dump([{
        'ros_topic_name': '/clock',
        'gz_topic_name': '/world/csa_factory/clock',
        'ros_type_name': 'rosgraph_msgs/msg/Clock',
        'gz_type_name': 'gz.msgs.Clock',
        'direction': 'GZ_TO_ROS',
        'qos_profile': 'CLOCK',
    }], sort_keys=False))
    actions = [Node(
        package='ros_gz_bridge', executable='parameter_bridge',
        name='csa_clock_bridge',
        parameters=[{'config_file': str(clock_yaml)}],
        output='screen',
    )]

    for idx, pose in enumerate(robot_poses[:count], 1):
        ns = f'agv_{idx:02d}'
        model_args = [' ', 'namespace:=', ns]
        if layout:
            # Mask only this AGV's cover. Other AGVs and the environment remain visible.
            own_bit = 1 << idx
            model_args += [' ', f'cover_visibility:={own_bit}',
                           ' ', f'lidar_visibility:={0xFFFFFFFF ^ own_bit}']
        bridge = Node(
            package='ros_gz_bridge', executable='parameter_bridge',
            namespace=ns, name='ros_gz_bridge',
            parameters=[{
                'config_file': str(robots_yaml),
                'expand_gz_topic_names': True,
                'use_sim_time': True,
            }], remappings=[('scan', 'scan_raw')] if ns == scan_relay_agv else [],
            output='screen',
        )
        spawn = Node(
            package='ros_gz_sim', executable='create',
            namespace=ns, output='screen',
            arguments=[
                '-name', ns,
                '-string', Command([
                    FindExecutable(name='xacro'), *model_args, ' ', str(robot_sdf),
                ]),
                '-x', str(pose['x']), '-y', str(pose['y']),
                '-z', str(pose.get('z', 0.15)),
                '-Y', str(pose.get('yaw', 0.0)),
            ],
        )
        actions.append(TimerAction(
            period=2.0 + (idx - 1) * delay,
            actions=[LogInfo(msg=f'Spawning {ns}'), bridge, spawn],
        ))
    return actions


def generate_launch_description():
    tb3_dir = Path(get_package_share_directory('nav2_minimal_tb3_sim'))
    return LaunchDescription([
        DeclareLaunchArgument('num_agvs', default_value='5'),
        DeclareLaunchArgument('spawn_delay', default_value='4.0'),
        DeclareLaunchArgument('layout_dir', default_value=''),
        DeclareLaunchArgument('test_scan_relay_agv', default_value='',
                              description='Route one AGV scan through the fault test relay'),
        AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', str(tb3_dir / 'models')),
        AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', str(tb3_dir.parent)),
        OpaqueFunction(function=_launch_robots),
    ])
