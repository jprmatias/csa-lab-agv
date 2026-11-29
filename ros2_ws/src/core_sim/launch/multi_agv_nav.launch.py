
"""One independent Nav2 stack per Gazebo Classic robot."""
import tempfile
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def _nav_stacks(context):
    core = Path(get_package_share_directory('core_sim'))
    bringup = Path(get_package_share_directory('nav2_bringup'))
    count = int(LaunchConfiguration('num_agvs').perform(context))
    poses = yaml.safe_load((core / 'config/agv_poses.yaml').read_text())['robots']
    if not 1 <= count <= len(poses):
        raise RuntimeError(f'num_agvs must be between 1 and {len(poses)}')

    base = yaml.safe_load((core / 'config/nav2_params.yaml').read_text())
    # Absolute topic names bypass the robot namespace; fix in memory.
    base['bt_navigator']['ros__parameters']['odom_topic'] = 'odom'
    base['local_costmap']['local_costmap']['ros__parameters']['voxel_layer']['scan']['topic'] = 'scan'
    base['global_costmap']['global_costmap']['ros__parameters']['obstacle_layer']['scan']['topic'] = 'scan'

    temp = Path(tempfile.mkdtemp(prefix='csa_nav_'))
    actions = []
    for i, pose in enumerate(poses[:count], 1):
        name = f'agv_{i:02d}'
        data = yaml.safe_load(yaml.safe_dump(base))
        amcl = data['amcl']['ros__parameters']
        amcl['set_initial_pose'] = True
        amcl['initial_pose'] = {
            'x': float(pose['x']), 'y': float(pose['y']),
            'z': 0.0, 'yaw': float(pose.get('yaw', 0.0)),
        }
        params = temp / f'{name}.yaml'
        params.write_text(yaml.safe_dump(data, sort_keys=False))
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(bringup / 'launch/bringup_launch.py')),
            launch_arguments={
                'namespace': name, 'slam': 'false',
                'map': str(core / 'maps/factory_map.yaml'),
                'params_file': str(params),
                'use_sim_time': 'true', 'autostart': 'true',
                'use_composition': 'true',
            }.items(),
        ))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('num_agvs', default_value='5'),
        OpaqueFunction(function=_nav_stacks),
    ])
