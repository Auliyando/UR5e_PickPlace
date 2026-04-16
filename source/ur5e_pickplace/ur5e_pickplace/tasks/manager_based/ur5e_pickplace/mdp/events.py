"""
Fungsi-fungsi event untuk environment UR5e Pick-and-Place.

Event ini mengatur state machine dari environment, khususnya transisi
dari tahap 'reaching' ke tahap 'placing'.
"""

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg, RewardManager
from isaaclab.utils.math import sample_uniform
import isaaclab.utils.math as math_utils

def reset_joints_absolute(
    env,
    env_ids: torch.Tensor,
    dof_pos_range: tuple[list[float], list[float]],
    dof_vel_range: tuple[float, float],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """
    Reset sendi robot ke posisi absolut tertentu (bukan offset dari default).
    Berguna kalau posisi default di USD itu 'tiduran' dan kita mau spawn 'berdiri'.
    """
    asset = env.scene[asset_cfg.name]
    
    if asset_cfg.joint_ids == slice(None):
        joint_ids = slice(None)
    else:
        joint_ids = torch.tensor(asset_cfg.joint_ids, dtype=torch.int, device=asset.device)

    pos_min = torch.tensor(dof_pos_range[0], device=asset.device)
    pos_max = torch.tensor(dof_pos_range[1], device=asset.device)
    
    num_envs = len(env_ids)
    
    joint_pos = math_utils.sample_uniform(
        pos_min, pos_max, (num_envs, len(pos_min)), device=asset.device
    )

    joint_vel = math_utils.sample_uniform(
        dof_vel_range[0], dof_vel_range[1], (num_envs, len(pos_min)), device=asset.device
    )
    asset.write_joint_state_to_sim(
        joint_pos, 
        joint_vel, 
        env_ids=env_ids, 
        joint_ids=joint_ids
    )

def reset_root_state_uniform(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg,
    pos_range: dict[str, tuple[float, float]],
    rot_range: dict[str, tuple[float, float]] | None = None,
):
    """
    Mengacak posisi root aset RELATIF TERHADAP environment-nya.
    """
    asset = env.scene[asset_cfg.name]
    
    root_state = asset.data.default_root_state[env_ids]
    env_origins = env.scene.env_origins[env_ids]

    pos_min = torch.tensor([pos_range["x"][0], pos_range["y"][0], pos_range["z"][0]], device=env.device)
    pos_max = torch.tensor([pos_range["x"][1], pos_range["y"][1], pos_range["z"][1]], device=env.device)
    
    random_offset = sample_uniform(pos_min, pos_max, (len(env_ids), 3), device=env.device)
    
    root_state[:, :3] = asset.data.default_root_state[env_ids, :3] + env_origins + random_offset

    if rot_range is None:
        root_state[:, 3:7] = asset.data.default_root_state[env_ids, 3:7]
    else:
        pass

    asset.write_root_state_to_sim(root_state, env_ids=env_ids)

def reset_task_state(env: ManagerBasedRLEnv, env_ids: torch.Tensor):
    """
    Event yang dijalankan sekali di awal episode (mode='reset').
    
    Tugasnya adalah menginisialisasi atau me-reset state internal
    environment, seperti tahap tugas saat ini.
    """
    if not hasattr(env, "task_stage"):
        env.task_stage = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
    else:
        env.task_stage[:] = 0

    if not hasattr(env, "object_is_grasped"):
        env.object_is_grasped = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    else:
        env.object_is_grasped[:] = False

    if not hasattr(env, "gripper_joint_idx"):
        robot = env.scene["robot"]
        joint_ids, _ = robot.find_joints("finger_joint")
        env.gripper_joint_idx = joint_ids[0] 


# def update_task_stage_and_grasp(
#     env: ManagerBasedRLEnv,
#     eef_cfg: SceneEntityCfg,
#     object_cfg: SceneEntityCfg,
#     robot_cfg: SceneEntityCfg,
#     grasp_thresh: float,
# ):
#     """
#     [VERSI DEBUGGING]
#     Event yang berjalan setiap step (mode='update') untuk mengelola transisi.
#     """
#     if not hasattr(env, "task_stage"):
#         # Panggil reset_task_state dengan argumen yang bener
#         reset_task_state(env, torch.arange(env.num_envs, device=env.device))

#     robot = env.scene[robot_cfg.name]
#     object_asset = env.scene[object_cfg.name]

#     eef_pos = robot.data.body_pos_w[:, 7, :] 
#     object_pos = object_asset.data.root_pos_w[:, :3]

#     dist_to_obj = torch.linalg.norm(eef_pos - object_pos, dim=1)
    
#     envs_ready_to_grasp = (dist_to_obj < grasp_thresh) & (env.task_stage == 0)

#     if torch.any(envs_ready_to_grasp):
#         grasp_env_ids = envs_ready_to_grasp.nonzero(as_tuple=False).squeeze(-1)

#         env.task_stage[grasp_env_ids] = 1
#         env.object_is_grasped[grasp_env_ids] = True
        
#         env.reward_manager.add_term_bonus("successful_grasp", grasp_env_ids)

#         joint_pos = robot.data.joint_pos[grasp_env_ids]
#         joint_vel = robot.data.joint_vel[grasp_env_ids]
        
#         joint_pos[:, env.gripper_joint_idx] = 0.8 
        
#         robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=grasp_env_ids)

#     grasped_env_ids = env.object_is_grasped.nonzero(as_tuple=False).squeeze(-1)

#     if grasped_env_ids.numel() > 0:        
#         eef_tf = robot.data.body_state_w[:, 7, :7]
#         object_state = object_asset.data.root_state_w
        
#         object_state[grasped_env_ids, :7] = eef_tf[grasped_env_ids] 
#         object_state[grasped_env_ids, 7:] = 0.0
        
#         object_asset.write_root_state_to_sim(object_state)

def update_task_stage_and_grasp(
    env: ManagerBasedRLEnv,
    eef_cfg: SceneEntityCfg,
    object_cfg: SceneEntityCfg,
    robot_cfg: SceneEntityCfg,
    ideal_grasp_offset_z: float, 
    grasp_thresh_xy: float,      
    grasp_thresh_z: float,       
):
    """
    [VERSI REVISI]
    Event yang berjalan setiap step (mode='update') untuk mengelola transisi.
    HANYA akan mentrigger grasp jika X-Y DAN Z-hover sudah pas.
    """
    if not hasattr(env, "task_stage"):
        reset_task_state(env, torch.arange(env.num_envs, device=env.device))

    robot = env.scene[robot_cfg.name]
    object_asset = env.scene[object_cfg.name]

    eef_pos = robot.data.body_pos_w[:, 7, :]
    object_pos = object_asset.data.root_pos_w[:, :3]

    dist_xy = torch.linalg.norm(eef_pos[:, :2] - object_pos[:, :2], dim=1)
    
    target_z_position = object_pos[:, 2] + ideal_grasp_offset_z
    dist_z = torch.abs(eef_pos[:, 2] - target_z_position)

    envs_ready_to_grasp = (dist_xy < grasp_thresh_xy) & (dist_z < grasp_thresh_z) & (env.task_stage == 0)

    if torch.any(envs_ready_to_grasp):
        grasp_env_ids = envs_ready_to_grasp.nonzero(as_tuple=False).squeeze(-1)

        env.task_stage[grasp_env_ids] = 1
        env.object_is_grasped[grasp_env_ids] = True
        
        env.reward_manager.add_term_bonus("successful_grasp", grasp_env_ids)
        
        joint_pos = robot.data.joint_pos[grasp_env_ids]
        joint_vel = robot.data.joint_vel[grasp_env_ids]
        
        joint_pos[:, env.gripper_joint_idx] = 0.8 
        
        robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=grasp_env_ids)

    grasped_env_ids = env.object_is_grasped.nonzero(as_tuple=False).squeeze(-1)
    if grasped_env_ids.numel() > 0:
        eef_tf = robot.data.body_state_w[:, 7, :7]
        object_state = object_asset.data.root_state_w
        object_state[grasped_env_ids, :7] = eef_tf[grasped_env_ids] 
        object_state[grasped_env_ids, 7:] = 0.0 
        object_asset.write_root_state_to_sim(object_state)

def check_for_nan_or_inf(tensor: torch.Tensor, name: str):
    """Mengecek tensor untuk NaN atau Inf dan langsung crash kalo ketemu."""
    if torch.isnan(tensor).any() or torch.isinf(tensor).any():
        print("\n" + "!"*80)
        print(f"   🚨🚨🚨 LEDAKAN FISIKA TERDETEKSI! 🚨🚨🚨")
        print(f"   'NaN' atau 'Inf' ditemukan di tensor: {name}")
        print(f"   DATA TENSORNYA (CONTOH):")
        print(tensor)
        print("   INI BUKTI FISIKA MELEDAK. Cek 'ur5e_cfg.py' (7 vs 14 mimic joints).")
        print("!"*80 + "\n")
        
        raise RuntimeError(f"NaN/Inf detected in '{name}' tensor!")