import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource

def generate_launch_description():
    core_sim_dir = get_package_share_directory('core_sim')
    nav2_bringup_dir = get_package_share_directory('nav2_bringup')

    # Caminhos para os teus ficheiros (ajusta os nomes se necessário)
    map_yaml_file = os.path.join(core_sim_dir, 'maps', 'factory_map.yaml')
    params_file = os.path.join(core_sim_dir, 'config', 'nav2_params.yaml')

    nav2_bringup = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(nav2_bringup_dir, 'launch', 'bringup_launch.py')),
        launch_arguments={
            'map': map_yaml_file,
            'params_file': params_file,
            'use_sim_time': 'true'
        }.items()
    )

    # Iniciar o RViz2 com a configuração default do Nav2
    rviz = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(nav2_bringup_dir, 'launch', 'rviz_launch.py')),
        launch_arguments={'use_sim_time': 'true'}.items()
    )

    return LaunchDescription([
        nav2_bringup,
        rviz
    ])