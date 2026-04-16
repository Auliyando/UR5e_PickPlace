# Di file: mdp/actions.py

import gymnasium as gym
import numpy as np
import torch
from dataclasses import MISSING
import math

from isaaclab.assets import Articulation
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

class CustomRelativeJointPositionAction(ActionTerm):
    """
    ActionTerm custom RELATIF yang aman:
    1. Action Space [-1, 1] eksplisit (Fix error SB3).
    2. Gerakan Incremental (Fix error sentakan ke default).
    3. Safety Clamping (Fix robot patah/meledak).
    """
    _asset: Articulation
    _action_space: gym.spaces.Box
    _raw_action: torch.Tensor
    _processed_action: torch.Tensor
    _scale: float
    
    # Tambahan buffer untuk batas fisik sendi
    _joint_lower_limits: torch.Tensor
    _joint_upper_limits: torch.Tensor

    def __init__(self, cfg: ActionTermCfg, env):
        super().__init__(cfg, env)
        
        # 1. Setup Aset
        self._asset = self._env.scene[self.cfg.asset_name]
        self._joint_ids, self._joint_names = self._asset.find_joints(self.cfg.joint_names)
        num_joints = len(self._joint_ids)
        self._scale = self.cfg.scale
        
        # 2. Ambil Batas Fisik Sendi (PENTING BUAT SAFETY!)
        # Kita ambil batas 'soft' dari fisika biar robot gak bablas
        limits = self._asset.data.soft_joint_pos_limits[:, self._joint_ids, :]
        self._joint_lower_limits = limits[:, :, 0] # Batas Bawah
        self._joint_upper_limits = limits[:, :, 1] # Batas Atas

        # 3. KUNCI: Definisi Action Space yang "SB3-Proof"
        # Kita bikin array eksplisit berisi -1.0 dan 1.0
        low = np.full((num_joints,), -1.0, dtype=np.float32)
        high = np.full((num_joints,), 1.0, dtype=np.float32)
        
        self._action_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)
        
        # 4. Buffer
        self._raw_action = torch.zeros(self.num_envs, num_joints, device=self.device)
        self._processed_action = torch.zeros(self.num_envs, num_joints, device=self.device)

        print(f"✅ Custom Relative Action Siap. Limits: [-1, 1]")

    @property
    def action_dim(self) -> int: return self._action_space.shape[0]
    @property
    def action_space(self) -> gym.spaces.Box: return self._action_space
    @property
    def raw_actions(self) -> torch.Tensor: return self._raw_action
    @property
    def processed_actions(self) -> torch.Tensor: return self._processed_action

    def process_actions(self, actions: torch.Tensor):
        # Simpan aksi mentah
        self._raw_action[:] = actions
        # Hitung increment (seberapa banyak nambah sudut)
        self._processed_action[:] = self._raw_action * self._scale

    def apply_actions(self):
        # 1. Ambil posisi sekarang
        current_joint_pos = self._asset.data.joint_pos[:, self._joint_ids]
        
        # 2. Tambahkan increment (Logika Relatif)
        target_joint_pos = current_joint_pos + self._processed_action
        
        # 3. KUNCI SAFETY: Clamp target biar gak nembus batas fisik robot!
        # Kalau gak ada ini, robot bisa muter terus sampe kabel putus (simulasi crash)
        target_joint_pos = torch.clamp(
            target_joint_pos, 
            min=self._joint_lower_limits, 
            max=self._joint_upper_limits
        )
        
        # 4. Kirim ke robot
        self._asset.set_joint_position_target(target_joint_pos, joint_ids=self._joint_ids)

@configclass
class CustomRelativeJointPositionActionCfg(ActionTermCfg):
    """Konfigurasi untuk CustomRelativeJointPositionAction."""
    class_type: type = CustomRelativeJointPositionAction
    
    asset_name: str = MISSING
    joint_names: list[str] = MISSING
    scale: float = 0.1

# Di file: mdp/actions.py

import gymnasium as gym
import torch
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass
from isaaclab.envs.mdp.actions.joint_actions_to_limits import JointPositionToLimitsAction

class SafeJointPositionToLimitsAction(JointPositionToLimitsAction):
    """
    Versi 'Safe' dari JointPositionToLimitsAction.
    Dia memaksa action_space jadi [-1, 1] SEJAK AWAL, tanpa nunggu fisika.
    """
    def __init__(self, cfg: ActionTermCfg, env):
        # Panggil init asli
        super().__init__(cfg, env)
        
        # KUNCI: TIMPA action_space-nya LANGSUNG DI SINI!
        # Kita gak peduli apa kata parent class, kita paksa -1 s/d 1.
        self._action_dim = len(self._joint_names)
        self._action_space = gym.spaces.Box(
            low=-1.0, 
            high=1.0, 
            shape=(self._action_dim,), 
            dtype='float32'
        )
        print(f"✅ [SafeAction] Action Space dipaksa [-1, 1] untuk {self._action_dim} sendi.")

    @property
    def action_space(self):
        return self._action_space

@configclass
class SafeJointPositionToLimitsActionCfg(ActionTermCfg):
    class_type: type = SafeJointPositionToLimitsAction
    asset_name: str = "robot"
    joint_names: list[str] = []
    scale: float = 1.0
    rescale_to_limits: bool = True # Wajib True biar logic parent jalan