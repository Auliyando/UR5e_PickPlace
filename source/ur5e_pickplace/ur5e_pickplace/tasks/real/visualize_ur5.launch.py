import os
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    # ==========================================
    # GANTI PATH INI SESUAI LOKASI FILE URDF KAMU
    # Contoh: '/home/aul/my_robot/ur5.urdf'
    urdf_path = '/home/rslab/ur5e_pickplace/source/ur5e_pickplace/ur5e_pickplace/tasks/real/robots/urdf/ur5e.urdf' 
    # ==========================================

    # Cek file ada atau nggak
    if not os.path.exists(urdf_path):
        print(f"ERROR: File URDF gak ketemu di {urdf_path}")
        return LaunchDescription([])

    # Baca isi file URDF jadi text biasa
    with open(urdf_path, 'r') as infp:
        robot_desc = infp.read()

    return LaunchDescription([
        # 1. Robot State Publisher (Penyebab robot muncul)
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            output='screen',
            parameters=[{'robot_description': robot_desc}]
        ),
        
        # 2. Buka RViz2 Otomatis
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            output='screen'
        )
    ])