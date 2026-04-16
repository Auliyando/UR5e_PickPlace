"""
Fungsi-fungsi reward untuk environment UR5e Pick-and-Place.

Desain reward di sini terinspirasi oleh paper:
Kim, B.; Kwon, G.; Park, C.; Kwon, N.K. The Task Decomposition
and Dedicated Reward-System-Based Reinforcement Learning Algorithm
for Pick-and-Place. Biomimetics 2023, 8, 240.
"""

import torch#type: ignore
from isaaclab.envs import ManagerBasedRLEnv #type: ignore
from isaaclab.managers import SceneEntityCfg #type: ignore
from isaaclab.utils.math import quat_apply #type: ignore

import torch#type: ignore
from isaaclab.envs import ManagerBasedRLEnv#type: ignore
from isaaclab.managers import SceneEntityCfg#type: ignore
from isaaclab.utils.math import quat_apply#type: ignore

def orientation_facing_reward(
    env: ManagerBasedRLEnv
) -> torch.Tensor:
    """
    Memberikan PENALTI agar 'wajah' gripper (SUMBU Y LOKAL)
    selalu lurus menghadap ke bawah (SUMBU Z NEGATIF DUNIA).

    Reward akan selalu negatif dan mendekati 0.0 saat orientasi sempurna.
    Dihitung untuk SEMUA environment (tanpa cek task_stage).
    """
    robot = env.scene["robot"]
    gripper_quat = robot.data.body_state_w[:, 6, 3:7] 
    local_face_vec = torch.tensor([0.0, 1.0, 0.0], device=env.device).repeat(env.num_envs, 1)
    gripper_face_vec_world = quat_apply(gripper_quat, local_face_vec)
    world_down_vec = torch.tensor([0.0, 0.0, -1.0], device=env.device).repeat(env.num_envs, 1)
    
    dot_product = torch.einsum('ij,ij->i', gripper_face_vec_world, world_down_vec)
    orientation_penalty = dot_product - 1.0
    
    return orientation_penalty

def reward_reaching_object_xy(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg,
    Kx: float = -2.0,
    Ky: float = -2.0
) -> torch.Tensor:
    """
    Reward untuk tahap 1: Menjangkau objek (pick).
    Dihitung untuk SEMUA environment.
    """
    robot = env.scene["robot"]
    
    all_eef_pos = robot.data.body_pos_w[:, 6, :] 
    # all_eef_pos = robot.data.body_pos_w[:, 7, :] 
    object_pos = env.scene[object_cfg.name].data.root_pos_w[:, :3]

    dist_err_x = all_eef_pos[:, 0] - object_pos[:, 0]
    dist_err_y = all_eef_pos[:, 1] - object_pos[:, 1]
    
    
    position_reward = ((Kx * (dist_err_x ** 2)) + (Ky * (dist_err_y ** 2)))
    
    # position_reward = torch.clamp(position_reward, min=-10.0, max = 0.0)
    return position_reward

def reward_reaching_object_z(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg,
    ideal_grasp_offset_z: float = 0.2, 
    Kz: float = -2.0
) -> torch.Tensor:
    """
    Reward untuk tahap 1: Menjangkau objek (pick).
    Dihitung untuk SEMUA environment.
    """
    robot = env.scene["robot"]
    
    all_eef_pos = robot.data.body_pos_w[:, 6, :] 
    object_pos = env.scene[object_cfg.name].data.root_pos_w[:, :3]
    
    target_z_position = object_pos[:, 2] + ideal_grasp_offset_z
    dist_err_z = all_eef_pos[:, 2] - target_z_position
    
    position_reward = (Kz * (dist_err_z ** 2))
    
    # position_reward = torch.clamp(position_reward, min=-10.0, max = 0.0)
    return position_reward

def high_minim(
    env: ManagerBasedRLEnv,
    eef_cfg: SceneEntityCfg,
    object_cfg: SceneEntityCfg,   
    ideal_grasp_offset_z: float = 0.2, 
) -> torch.Tensor:
    robot = env.scene["robot"]
    
    all_eef_pos = robot.data.body_pos_w[:, 6, :] 
    object_pos = env.scene[object_cfg.name].data.root_pos_w[:, :3]
    
    target_z_position = object_pos[:, 2] + ideal_grasp_offset_z
    under = all_eef_pos[:, 2] < target_z_position
    return under

def is_alive(env: ManagerBasedRLEnv) -> torch.Tensor:
    """
    Mengembalikan nilai 1.0 untuk setiap environment yang masih 'hidup'.
    Nanti di config, kita kasih weight NEGATIF.
    
    Tujuannya: Memaksa agen untuk menyelesaikan tugas SECEPAT MUNGKIN
    agar tidak terus-menerus kena potongan nilai.
    """
    return torch.ones(env.num_envs, device=env.device)

def object_reached_bonus(
    env: ManagerBasedRLEnv,
    eef_cfg: SceneEntityCfg,
    object_cfg: SceneEntityCfg,
    dist_threshold: float = 0.02,        
    orientation_threshold: float = 0.95, 
    ideal_grasp_offset_z: float = 0.2
) -> torch.Tensor:
    """
    Terminasi (Sukses) HANYA JIKA:
    1. Jarak gripper ke target < dist_threshold
    2. Orientasi gripper lurus ke bawah > orientation_threshold
    """
    robot = env.scene[eef_cfg.name]
    eef_pos = robot.data.body_pos_w[:, eef_cfg.body_ids[0], :]
    object_pos = env.scene[object_cfg.name].data.root_pos_w[:, :3]
    
    target_pos = object_pos.clone()
    target_pos[:, 2] += ideal_grasp_offset_z
    distance = torch.norm(eef_pos - target_pos, dim=1)
    is_position_valid = distance < dist_threshold

    gripper_quat = robot.data.body_state_w[:, eef_cfg.body_ids[0], 3:7]
    local_face_vec = torch.tensor([0.0, 1.0, 0.0], device=env.device).repeat(env.num_envs, 1)
    gripper_face_vec_world = quat_apply(gripper_quat, local_face_vec)
    world_down_vec = torch.tensor([0.0, 0.0, -1.0], device=env.device).repeat(env.num_envs, 1)
    
    dot_product = torch.einsum('ij,ij->i', gripper_face_vec_world, world_down_vec)
    is_orientation_valid = dot_product > orientation_threshold
    
    return is_position_valid & is_orientation_valid

def action_penalty(
        env: ManagerBasedRLEnv, 
        asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """
    Penalti energi untuk menekan aksi yang berlebihan.

    Ini mendorong robot untuk bergerak lebih efisien. Desain berdasarkan
    Persamaan (18) dari paper referensi.
    """
    
    torques = env.scene[asset_cfg.name].data.applied_torque
    
    total_force_magnitude = torch.sum(torch.abs(torques), dim=1)
    
    energy_reward = -0.00003 * total_force_magnitude
    
    return energy_reward

def object_out_of_bounds_penalty(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg,
    max_dist_from_center: float
) -> torch.Tensor:
    """
    Memberikan penalti BESAR (nilai 1.0) jika objek keluar dari workspace.
    Digunakan untuk mencegah reward hacking (mendorong objek keluar).
    """
    object_pos_world = env.scene[object_cfg.name].data.root_pos_w
    
    env_origins = env.scene.env_origins
    object_pos_relative = object_pos_world - env_origins
    
    is_out = torch.any(torch.abs(object_pos_relative) > max_dist_from_center, dim=1)
    
    return is_out.float()

def object_moved_penalty(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg,
    velocity_threshold: float = 0.005 
) -> torch.Tensor:
    """
    Memberikan PENALTI jika objek bergerak (digeser robot).
    
    Logika:
    Kita cek kecepatan linear (Linear Velocity) objek.
    Jika > threshold, berarti objek sedang didorong/digeser.
    Semakin kencang didorong, semakin besar hukumannya.
    """
    object_data = env.scene[object_cfg.name].data
    lin_vel_norm = torch.norm(object_data.root_lin_vel_w, dim=-1)
    
    is_moving = lin_vel_norm > velocity_threshold
    penalty = torch.where(is_moving, -1, 0.0)

    return penalty