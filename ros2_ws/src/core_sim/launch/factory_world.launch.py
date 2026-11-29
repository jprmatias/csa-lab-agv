import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

def generate_launch_description():
    # Define o modelo do TurtleBot3 a usar
    tb3_model = 'waffle'
    os.environ['TURTLEBOT3_MODEL'] = tb3_model

    # Caminhos para os packages
    core_sim_dir = get_package_share_directory('core_sim')
    gazebo_ros_dir = get_package_share_directory('gazebo_ros')
    
    # Substitui 'factory.world' pelo caminho real dentro do teu package se estiver noutra subpasta
    world_path = os.path.join(core_sim_dir, 'worlds', 'factory.world')

    # Lançar o Gazebo Server (gzserver) com o teu mundo
    gzserver = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(gazebo_ros_dir, 'launch', 'gzserver.launch.py')),
        launch_arguments={'world': world_path}.items()
    )

    # Lançar o Gazebo Client (gzclient) para a interface gráfica
    gzclient = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(gazebo_ros_dir, 'launch', 'gzclient.launch.py'))
    )

    # Lançar o state publisher do TurtleBot3
    tb3_state_publisher = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('turtlebot3_gazebo'), 'launch', 'robot_state_publisher.launch.py')
        ),
        launch_arguments={'use_sim_time': 'true'}.items()
    )

    # Spawn do TurtleBot3 no Gazebo (podes ajustar o x e y inicial)
    spawn_turtlebot = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('turtlebot3_gazebo'), 'launch', 'spawn_turtlebot3.launch.py')
        ),
        launch_arguments={
            'x_pose': '0.0',
            'y_pose': '0.0'
        }.items()
    )

    return LaunchDescription([
        gzserver,
        gzclient,
        tb3_state_publisher,
        spawn_turtlebot
    ])