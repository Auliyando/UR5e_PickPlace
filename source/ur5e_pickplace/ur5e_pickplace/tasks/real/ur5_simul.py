import rclpy
from rclpy.node import Node
import torch
import numpy as np
import random
import time

# Message types
from sensor_msgs.msg import JointStates
from visualization_msgs.msg import Marker 
from std_msgs.msg import Header

class UR5RvizSim(Node):
    def __init__(self):
        super().__init__('ur5_rviz_sim')

        # ---------------------------------------------------------
        # 1. SETUP MODEL
        # ---------------------------------------------------------
        self.get_logger().info("Loading Model...")
        # Ganti path sesuai lokasi file .pt kamu
        # self.model = torch.jit.load("/path/to/policy.pt") 
        # self.model.eval()
        
        # --- DUMMY MODEL (Hapus blok ini kalau model .pt udah diload) ---
        # Karena aku ga punya file .pt mu, aku pake dummy function biar script jalan
        try:
            self.model = torch.jit.load("/home/rslab/ur5e_pickplace/logs/rsl_rl/UR5e_PickPlace_RSL/2026-01-09_11-33-10/exported/policy.pt")
            self.model.eval() # Mode evaluasi (penting!)
        except Exception as e:
            self.get_logger().error(f"Gagal load model: {e}")
            return
        
        self.device = torch.device("cpu")

        # Config (Samakan dengan training)
        self.dt = 0.02 # 50Hz
        self.action_scale = 0.5
        self.dof_pos_scale = 1.0
        self.dof_vel_scale = 0.05
        self.default_dof_pos = torch.tensor([0.0, -1.57, 0.0, -1.57, 0.0, 0.0], device=self.device)

        # STATE ROBOT (Disimpan di variabel internal, bukan baca dari sensor)
        # Mulai dari posisi home
        self.sim_joint_pos = self.default_dof_pos.clone()
        self.sim_joint_vel = torch.zeros(6, device=self.device)
        self.last_action = torch.zeros(6, device=self.device)

        # Target Awal
        self.target_pos = np.array([0.5, 0.0, 0.3])
        self.change_target_timer = 0

        # ---------------------------------------------------------
        # 2. ROS PUBLISHERS
        # ---------------------------------------------------------
        # Kita PUBLISH joint_states biar RViz ngupdate gambar robotnya
        self.pub_joint_states = self.create_publisher(JointStates, '/joint_states', 10)
        self.pub_marker = self.create_publisher(Marker, '/target_marker', 10)

        # Timer Loop
        self.timer = self.create_timer(self.dt, self.simulation_loop)
        
        self.get_logger().info("Simulasi RViz Started. Buka RViz sekarang!")

    def generate_new_target(self):
        x = random.uniform(0.3, 0.7)
        y = random.uniform(-0.4, 0.4)
        z = random.uniform(0.01, 0.05)
        self.target_pos = np.array([x, y, z])
        self.get_logger().info(f"Target Pindah ke: {self.target_pos}")

    def simulation_loop(self):
        # 1. Update Target Logic
        self.change_target_timer += 1
        if self.change_target_timer > 1000: 
            self.generate_new_target()
            self.change_target_timer = 0
            
        # 2. Build Observation
        with torch.no_grad():
            obs_pos = (self.sim_joint_pos - self.default_dof_pos) * self.dof_pos_scale
            obs_vel = self.sim_joint_vel * self.dof_vel_scale
            obs_target = torch.tensor(self.target_pos, device=self.device, dtype=torch.float32)
            obs_last_action = self.last_action

            # Gabung (Sesuaikan urutan training!)
            obs = torch.cat([obs_pos, obs_vel, obs_target, obs_last_action], dim=-1)
            obs = obs.unsqueeze(0) # Batch dim

            # 3. Inference Model
            raw_actions = self.model(obs).squeeze(0) # Output model
            
            # Simpan last action buat next loop
            self.last_action = raw_actions

            # 4. PHYSICS STEP (Simulasi Sederhana)
            # Kita hitung posisi baru berdasarkan output model
            # Asumsi: Action adalah velocity command atau position delta
            
            # Cara hitung posisi baru: Posisi Lama + (Action * Scale * DT)
            # Ini simulasi integritas paling basic (Euler Integration)
            delta_pos = raw_actions * self.action_scale * self.dt 
            
            # Update posisi robot internal
            self.sim_joint_pos = self.sim_joint_pos + delta_pos
            
            # Update velocity (biar input obs_vel bener di next step)
            self.sim_joint_vel = raw_actions * self.action_scale # Estimasi vel

        # 5. VISUALISASI KE RVIZ
        self.publish_to_rviz()

    def publish_to_rviz(self):
        now = self.get_clock().now().to_msg()

        # A. Publish Robot Joints
        msg = JointStates()
        msg.header = Header()
        msg.header.stamp = now
        msg.header.frame_id = "base_link" # Atau 'base'
        # Nama joint harus sama dengan URDF UR5
        msg.name = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 
                    'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
        msg.position = self.sim_joint_pos.tolist()
        self.pub_joint_states.publish(msg)

        # B. Publish Target Marker
        marker = Marker()
        marker.header.frame_id = "base_link"
        marker.header.stamp = now
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.scale.x = 0.05; marker.scale.y = 0.05; marker.scale.z = 0.05
        marker.color.a = 1.0; marker.color.r = 0.0; marker.color.g = 1.0 # Ungu
        marker.pose.position.x = self.target_pos[0]
        marker.pose.position.y = self.target_pos[1]
        marker.pose.position.z = self.target_pos[2]
        self.pub_marker.publish(marker)

def main(args=None):
    rclpy.init(args=args)
    node = UR5RvizSim()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()