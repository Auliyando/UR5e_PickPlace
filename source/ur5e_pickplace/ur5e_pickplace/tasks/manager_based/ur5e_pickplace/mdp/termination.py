# Di dalam file: custom_mdp.py

import torch
from typing import List
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply

def successful_placement(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg,
    target_cfg: SceneEntityCfg,
    distance_thresh: float
) -> torch.Tensor:
    """
    Terminasi jika objek berhasil ditempatkan di dekat target.
    (Versi sederhana tanpa logika reward).
    """
    object_pos = env.scene[object_cfg.name].data.root_pos_w
    target_pos = env.scene[target_cfg.name].data.root_pos_w
    
    dist_to_target = torch.norm(object_pos - target_pos, dim=1)
    
    return dist_to_target < distance_thresh

def object_is_far(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg,
    max_dist_from_center: float
) -> torch.Tensor:
    """
    Terminasi jika objek jatuh atau terlempar terlalu jauh dari
    PUSAT "APARTEMEN"-NYA (env_origin), bukan pusat dunia.
    """
    object_pos_world = env.scene[object_cfg.name].data.root_pos_w
    
    env_origins = env.scene.env_origins
    
    object_pos_relative = object_pos_world - env_origins
    
    is_out_of_bounds = torch.any(torch.abs(object_pos_relative) > max_dist_from_center, dim=1)
    
    return is_out_of_bounds

def object_reached(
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