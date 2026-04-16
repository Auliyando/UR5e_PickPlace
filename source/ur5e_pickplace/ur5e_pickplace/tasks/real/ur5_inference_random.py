import rclpy
from rclpy.node import Node
import torch
import numpy as np
import random

# Message types
from sensor_msgs.msg import JointStates
from std_msgs.msg import Float64MultiArray
from visualization_msgs.msg import Marker # Buat nampilin target di RViz

class UR5RLInference(Node):
    def __init__(self):
        super().__init__('ur5_rl_inference')

        # ---------------------------------------------------------
        # 1. SETUP MODEL & CONFIG
        # ---------------------------------------------------------
        self.get_logger().info("Loading Model .pt ...")
        
        # Ganti path ini sesuai lokasi file .pt kamu
        # Pastikan pake absolute path biar aman
        try:
            self.model = torch.jit.load("/home/rslab/ur5e_pickplace/logs/rsl_rl/UR5e_PickPlace_RSL/2026-01-09_11-33-10/model_2999.pt")
            self.model.eval() # Mode evaluasi (penting!)
        except Exception as e:
            self.get_logger().error(f"Gagal load model: {e}")
            return

        # KONFIGURASI (Harus sama persis dengan config training di Isaac Lab!)
        self.device = torch.device("cpu") # Pake CPU aja buat inferensi 1 robot
        
        # Scaling factors (Cek di config.yaml Isaac Lab bagian 'normalization')
        self.action_scale = 0.5   # Contoh: scaling output model ke real command
        self.dof_pos_scale = 1.0  
        self.dof_vel_scale = 0.05
        
        # Posisi Default/Home Robot (dalam radian)
        # Harus sama dengan 'default_dof_pos' di training
        self.default_dof_pos = torch.tensor([0.0, -1.57, 0.0, -1.57, 0.0, 0.0], device=self.device)

        # Buffer data
        self.current_joint_pos = None
        self.current_joint_vel = None
        self.last_action = torch.zeros(6, device=self.device) # Mulai dengan 0
        
        # Target Random
        self.target_pos = np.array([0.5, 0.0, 0.3]) # Inisialisasi awal
        self.change_target_timer = 0

        # ---------------------------------------------------------
        # 2. ROS COMM
        # ---------------------------------------------------------
        # Subscribe ke status robot
        self.sub_joints = self.create_subscription(
            JointStates, '/joint_states', self.joint_callback, 10)

        # Publish perintah gerak (sesuaikan topik controller kamu)
        # Kalau simulation only di RViz tanpa Gazebo, mungkin butuh approach beda,
        # tapi ini asumsi kamu nembak ke controller standar.
        self.pub_cmd = self.create_publisher(
            Float64MultiArray, '/forward_position_controller/commands', 10)
        
        # Publish Marker Visualisasi Target (Bola Merah)
        self.pub_marker = self.create_publisher(Marker, '/target_marker', 10)

        # Control Loop (misal 50Hz / 0.02s)
        self.dt = 0.02 
        self.timer = self.create_timer(self.dt, self.control_loop)
        
        self.get_logger().info("Node Siap! Menunggu data joint states...")

    def joint_callback(self, msg):
        # Mapping nama joint UR5 standar ke urutan array
        # Isaac Lab biasanya urutannya: shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3
        # Pastikan urutan ini SAMA dengan urutan training!
        joint_names = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 
                       'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
        
        pos_list = []
        vel_list = []
        
        try:
            for name in joint_names:
                idx = msg.name.index(name)
                pos_list.append(msg.position[idx])
                vel_list.append(msg.velocity[idx])
                
            self.current_joint_pos = torch.tensor(pos_list, device=self.device, dtype=torch.float32)
            self.current_joint_vel = torch.tensor(vel_list, device=self.device, dtype=torch.float32)
        except ValueError:
            pass # Nunggu semua joint available

    def generate_new_target(self):
        # Bikin target random di depan robot (koordinat meter)
        x = random.uniform(0.3, 0.6)
        y = random.uniform(-0.3, 0.3)
        z = random.uniform(0.01, 0.05)
        self.target_pos = np.array([x, y, z])
        self.get_logger().info(f"Target Baru: {self.target_pos}")

    def control_loop(self):
        if self.current_joint_pos is None:
            return

        # Logic ganti target tiap 5 detik (5 detik / 0.02dt = 250 steps)
        self.change_target_timer += 1
        if self.change_target_timer > 250:
            self.generate_new_target()
            self.change_target_timer = 0
            
        # Visualisasi Target di RViz
        self.publish_target_marker()

        # ---------------------------------------------------------
        # 3. BUILD OBSERVATION (Input Model)
        # Total harus sesuai dimensi input model kamu
        # ---------------------------------------------------------
        with torch.no_grad():
            # a. Normalize Joint Pos: (pos - default) * scale
            obs_pos = (self.current_joint_pos - self.default_dof_pos) * self.dof_pos_scale
            
            # b. Normalize Joint Vel: vel * scale
            obs_vel = self.current_joint_vel * self.dof_vel_scale
            
            # c. Object Pos (Relative to Robot Base)
            # Biasanya input training itu 'posisi target' atau 'jarak ke target'?
            # Asumsi: Inputnya adalah posisi absolut target (x,y,z)
            obs_target = torch.tensor(self.target_pos, device=self.device, dtype=torch.float32)
            
            # d. Last Action (Raw output sebelumnya)
            obs_last_action = self.last_action

            # GABUNGKAN SEMUA (Concatenate)
            # Urutan harus SAMA PERSIS dengan saat training di Isaac Lab!
            # Urutan umum: [pos, vel, object_pos, last_action]
            obs = torch.cat([obs_pos, obs_vel, obs_target, obs_last_action], dim=-1)
            
            # Tambah dimensi batch (Model butuh input [1, input_dim])
            obs = obs.unsqueeze(0)

            # ---------------------------------------------------------
            # 4. INFERENCE & ACTION PROCESSING
            # ---------------------------------------------------------
            # Jalankan model
            raw_actions = self.model(obs) # Output shape [1, 6]
            raw_actions = raw_actions.squeeze(0) # Jadi shape [6]

            # Simpan untuk next loop (sebagai last_action input)
            self.last_action = raw_actions 

            # PROSES OUTPUT (JointPositionActionCfg)
            # IsaacLab Action: biasanya Delta Position atau Scaled Position
            # Rumus umum: target = current_pos + (action * scale * dt) 
            # ATAU direct: target = current_pos + (action * scale)
            
            # Contoh Implementasi Delta:
            delta = raw_actions * self.action_scale
            target_joint_command = self.current_joint_pos + delta
            
            # Publish ke Robot/Simulasi
            msg = Float64MultiArray()
            msg.data = target_joint_command.tolist()
            self.pub_cmd.publish(msg)

    def publish_target_marker(self):
        marker = Marker()
        marker.header.frame_id = "base_link" # Atau 'base'
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.scale.x = 0.05; marker.scale.y = 0.05; marker.scale.z = 0.05
        marker.color.a = 1.0; marker.color.r = 1.0 # Merah
        marker.pose.position.x = self.target_pos[0]
        marker.pose.position.y = self.target_pos[1]
        marker.pose.position.z = self.target_pos[2]
        self.pub_marker.publish(marker)

def main(args=None):
    rclpy.init(args=args)
    node = UR5RLInference()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()