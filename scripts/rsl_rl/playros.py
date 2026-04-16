"""
Script Inference Isaac Sim -> ROS 2 Bridge (Final Fixed Version)
"""

import argparse
import sys
import os
import time
import numpy as np
import torch
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

# Isaac Lab imports
from isaaclab.app import AppLauncher
import cli_args

# --- ARGUMENTS ---
parser = argparse.ArgumentParser(description="Run Isaac Sim Agent connected to ROS 2.")
parser.add_argument("--num_envs", type=int, default=1, help="Must be 1 for ROS bridge.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--use_pretrained_checkpoint", action="store_true", help="Use pretrained.")

# cli_args menangani --checkpoint, --seed, dll secara otomatis
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# Force num_envs = 1
args_cli.num_envs = 1
sys.argv = [sys.argv[0]] + hydra_args

# Launch Isaac Sim
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# --- IMPORTS SETELAH APP LAUNCH ---
import gymnasium as gym
from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, RslRlOnPolicyRunnerCfg # <--- TAMBAHAN PENTING
from isaaclab.envs import ManagerBasedRLEnvCfg

# Import Task Utils
import isaaclab_tasks
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg, load_cfg_from_registry 
import ur5e_pickplace.tasks 
# ...

# --- KELAS JEMBATAN ROS 2 ---
class RosBridgeNode(Node):
    def __init__(self, default_pos):
        super().__init__('isaac_ros_bridge')
        
        # --- CONFIGURATION ---
        self.joint_names = [
            'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
            'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint'
        ]
        
        self.default_pos = np.array(default_pos, dtype=np.float32)
        
        # Buffers
        self.current_joint_pos = np.zeros(6, dtype=np.float32)
        self.current_joint_vel = np.zeros(6, dtype=np.float32)
        self.last_action = np.zeros(6, dtype=np.float32)
        
        # --- HARDCODED OBJECT POSITION ---
        # GANTI INI SESUAI POSISI OBJEK DI GAZEBO
        self.object_pos = np.array([0.5, 0.5, 0.0], dtype=np.float32) 
        print(f"🎯 Target Object Fixed at: {self.object_pos}")

        # ROS Communication
        self.create_subscription(JointState, '/joint_states', self.cb_joints, 10)
        
        self.pub_traj = self.create_publisher(
            JointTrajectory, 
            '/scaled_joint_trajectory_controller/joint_trajectory', 
            10
        )
        
        print("✅ ROS Bridge Initialized. Waiting for joint states...")

    def cb_joints(self, msg):
        for i, name in enumerate(self.joint_names):
            if name in msg.name:
                idx = msg.name.index(name)
                self.current_joint_pos[i] = msg.position[idx]
                self.current_joint_vel[i] = msg.velocity[idx]

    def get_observation_tensor(self, device):
        # 1. Joint Pos Relative
        obs_j_pos = self.current_joint_pos - self.default_pos
        # 2. Joint Vel Relative
        obs_j_vel = self.current_joint_vel
        # 3. Object Pos (Hardcoded)
        obs_obj = self.object_pos
        # 4. Last Action
        obs_act = self.last_action
        
        obs_numpy = np.concatenate([obs_j_pos, obs_j_vel, obs_obj, obs_act])
        obs_tensor = torch.from_numpy(obs_numpy).float().to(device).unsqueeze(0)
        return obs_tensor

    def publish_action(self, raw_action_tensor, action_scale):
        raw_action = raw_action_tensor.detach().cpu().numpy()[0]
        self.last_action = raw_action
        
        # Hitung Target Posisi
        target_pos = self.default_pos + (raw_action * action_scale)
        
        msg = JointTrajectory()
        msg.joint_names = self.joint_names
        point = JointTrajectoryPoint()
        point.positions = target_pos.tolist()
        
        # Control Loop 50Hz = 0.02s
        point.time_from_start.nanosec = int(0.02 * 1e9) 
        msg.points.append(point)
        
        self.pub_traj.publish(msg)

# --- MAIN FUNCTION ---
def main():
    # 1. Load Config Environment
    env_cfg = parse_env_cfg(args_cli.task, num_envs=1)
    
    # 2. Config Runner (FIXED)
    # Masalah Lama: Kita bikin config kosong -> KeyError 'class_name'
    # Solusi Baru: Kita ambil config asli dari Registry Task
    print(f"[INFO] Loading agent config for task: {args_cli.task}")
    
    # Default entry point untuk RSL_RL biasanya "rsl_rl_cfg_entry_point"
    # Kita coba load config default task tersebut
    try:
        agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    except Exception as e:
        print(f"[ERROR] Failed to load agent config from registry: {e}")
        print("Fallback: Using default RslRlOnPolicyRunnerCfg (Might fail if params missing)")
        agent_cfg = RslRlOnPolicyRunnerCfg()

    # Update config dengan argumen CLI (seed, device, dll)
    # update_rsl_rl_cfg sekarang menerima config yang sudah BERISI (tidak kosong)
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)

    # Fix Experiment Name if Missing
    if not isinstance(agent_cfg.experiment_name, str):
        agent_cfg.experiment_name = args_cli.task
    
    # --- LOGIKA CHECKPOINT (Tetap Sama) ---
    if args_cli.checkpoint:
        resume_path = args_cli.checkpoint
        print(f"[INFO] Using direct checkpoint path: {resume_path}")
    else:
        log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    if not os.path.exists(resume_path):
        print(f"[ERROR] Checkpoint file not found: {resume_path}")
        sys.exit(1)

    log_dir = os.path.dirname(resume_path)
    # ----------------------------------------

    # Dummy environment creation
    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # Load Runner & Policy
    print(f"[INFO]: Loading model from: {resume_path}")
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    
    # 3. Init ROS 2 Bridge
    rclpy.init()
    
    # Default Pose (SAMA DENGAN GAZEBO L-SHAPE)
    default_pose = [0.0, -1.5708, 0.0, -1.5708, 0.0, 0.0]
    
    ros_bridge = RosBridgeNode(default_pos=default_pose)
    
    print("🚀 BRIDGE ACTIVE: Isaac Brain (Hardcoded Target) <--> Gazebo Body")
    
    # 4. Control Loop
    dt = 0.02 # 50Hz
    
    # ACTION SCALE
    ACTION_SCALE = 0.5 
    
    while simulation_app.is_running():
        start_time = time.time()
        
        # A. Update Data ROS
        rclpy.spin_once(ros_bridge, timeout_sec=0.001)
        
        # B. Bangun Observasi (Raw Tensor)
        obs_tensor = ros_bridge.get_observation_tensor(device=env.unwrapped.device)
        
        # --- PERBAIKAN: BUNGKUS KE DICTIONARY ---
        # rsl_rl mengharapkan input dict dengan key "policy"
        obs_dict = {"policy": obs_tensor}
        # ----------------------------------------
        
        # C. Inference
        with torch.inference_mode():
            # Masukkan dictionary, bukan raw tensor
            actions = policy(obs_dict)
            
        # D. Kirim Aksi
        ros_bridge.publish_action(actions, action_scale=ACTION_SCALE)
        
        # E. Jaga Timing
        process_time = time.time() - start_time
        sleep_time = dt - process_time
        if sleep_time > 0:
            time.sleep(sleep_time)
            
    ros_bridge.destroy_node()
    rclpy.shutdown()
    env.close()

if __name__ == "__main__":
    main()
    simulation_app.close()