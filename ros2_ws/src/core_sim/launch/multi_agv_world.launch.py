
"""Gazebo Classic: factory + N TurtleBot3 Waffle with independent ROS namespaces."""
import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch.conditions import IfCondition
from launch_ros.actions import Node


def _robots(context):
    package = Path(get_package_share_directory('core_sim'))
    count = int(LaunchConfiguration('num_agvs').perform(context))
    poses = yaml.safe_load((package / 'config/agv_poses.yaml').read_text())['robots']
    if not 1 <= count <= len(poses):
        raise RuntimeError(f'num_agvs must be between 1 and {len(poses)}')

    tb3 = Path(get_package_share_directory('turtlebot3_gazebo'))
    sdf = tb3 / 'models/turtlebot3_waffle/model-1_4.sdf'
    if not sdf.is_file():
        raise RuntimeError('Gazebo Classic TurtleBot3 Waffle SDF not found: ' + str(sdf))

    urdf = Path(get_package_share_directory('turtlebot3_description')) / 'urdf/turtlebot3_waffle.urdf'
    if not urdf.is_file():
        raise RuntimeError('Robot URDF not found: ' + str(urdf))
    description = urdf.read_text()

    generated_dir = Path(tempfile.mkdtemp(prefix='csa_agv_'))
    actions = []
    for index, pose in enumerate(poses[:count], 1):
        name = f'agv_{index:02d}'
        tree = ET.parse(sdf)
        root = tree.getroot()
        # Namespace every Gazebo ROS plugin, including LiDAR and diff drive.
        for plugin in root.iter('plugin'):
            if 'libgazebo_ros_' not in plugin.attrib.get('filename', ''):
                continue
            ros = plugin.find('ros')
            if ros is None:
                ros = ET.SubElement(plugin, 'ros')
            namespace = ros.find('namespace')
            if namespace is None:
                namespace = ET.SubElement(ros, 'namespace')
            namespace.text = '/' + name
            remaps = [n.text for n in ros.findall('remapping')]
            for rule in ('/tf:=tf', '/tf_static:=tf_static'):
                if rule not in remaps:
                    ET.SubElement(ros, 'remapping').text = rule

        # Camera is unnecessary for the first traffic tests and expensive at scale.
        for parent in root.iter():
            for sensor in list(parent):
                if sensor.tag == 'sensor' and sensor.attrib.get('type') == 'camera':
                    parent.remove(sensor)

        model_path = generated_dir / f'{name}.sdf'
        tree.write(model_path, encoding='unicode', xml_declaration=True)
        actions.append(Node(
            package='robot_state_publisher', executable='robot_state_publisher',
            namespace=name, name='robot_state_publisher',
            parameters=[{'robot_description': description, 'use_sim_time': True}],
            remappings=[('/tf', 'tf'), ('/tf_static', 'tf_static')],
            output='screen',
        ))
        actions.append(TimerAction(
            period=3.0 + 2.0 * (index - 1),
            actions=[Node(
                package='gazebo_ros', executable='spawn_entity.py',
                arguments=['-entity', name, '-file', str(model_path),
                           '-robot_namespace', '/' + name,
                           '-x', str(pose['x']), '-y', str(pose['y']),
                           '-z', '0.05', '-Y', str(pose.get('yaw', 0.0))],
                output='screen',
            )],
        ))
    return actions


def generate_launch_description():
    os.environ['TURTLEBOT3_MODEL'] = 'waffle'
    package = Path(get_package_share_directory('core_sim'))
    gazebo = Path(get_package_share_directory('gazebo_ros'))
    gzserver = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(gazebo / 'launch/gzserver.launch.py')),
        launch_arguments={'world': str(package / 'worlds/factory.world')}.items(),
    )
    gzclient = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(gazebo / 'launch/gzclient.launch.py')),
        condition=IfCondition(LaunchConfiguration('gui')),
    )
    return LaunchDescription([
        DeclareLaunchArgument('num_agvs', default_value='5'),
        DeclareLaunchArgument('gui', default_value='true'),
        gzserver, gzclient, OpaqueFunction(function=_robots),
    ])
