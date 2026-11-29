"""Launch CSA factory on modern Gazebo Sim (Jetty, via ros_gz_sim)."""
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def _world(context):
    pkg = Path(get_package_share_directory('core_sim'))
    gazebo = Path(get_package_share_directory('ros_gz_sim'))
    layout = LaunchConfiguration('layout_dir').perform(context)
    headless = LaunchConfiguration('headless').perform(context).lower() == 'true'
    world = Path(layout) / 'world.sdf' if layout else pkg / 'worlds' / 'factory_jetty.sdf'
    if not world.is_file():
        raise RuntimeError(f'Missing world: {world}')
    return [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(gazebo / 'launch' / 'gz_sim.launch.py')),
            launch_arguments={
                'gz_args': f'-r {"-s --headless-rendering " if headless else ""}-v 2 {world}',
                'on_exit_shutdown': 'true',
            }.items(),
        ),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('layout_dir', default_value=''),
        DeclareLaunchArgument('headless', default_value='false',
                              description='Run Gazebo server-only for CPU/GPU-efficient 20-AGV tests'),
        OpaqueFunction(function=_world),
    ])
