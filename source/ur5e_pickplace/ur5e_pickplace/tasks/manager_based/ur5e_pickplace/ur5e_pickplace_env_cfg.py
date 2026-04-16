# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Konfigurasi environment Pick-and-Place untuk UR5e menggunakan arsitektur Manager-Based.
Dibuat ulang berdasarkan referensi resmi Isaac Lab.
"""
import math
import isaaclab.sim as sim_utils
import isaaclab.sim.spawners as spawners
from isaaclab.assets import ArticulationCfg, RigidObjectCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import (
    ActionTermCfg as ActionTerm,
    ObservationGroupCfg as ObsGroup,
    ObservationTermCfg as ObsTerm,
    RewardTermCfg as RewTerm,
    SceneEntityCfg,
    TerminationTermCfg as DoneTerm,
    CommandTerm as CommandTerm,
    CurriculumTermCfg as CurrTerm,
    EventTermCfg as EventTerm
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg, CollisionPropertiesCfg
from isaaclab.envs.mdp.actions import JointPositionToLimitsActionCfg, JointPositionActionCfg, RelativeJointPositionAction
from . import mdp 
from .mdp import termination, rewards, observation, events, command,action
from .ur5e_cfg import UR5E_GRIPPER_CAMERA_CFG
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
import isaaclab_tasks.manager_based.manipulation.reach.mdp as mdp
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
from isaaclab_assets import UR10_CFG  # isort: skip

@configclass
class YcbObjectCfg(RigidObjectCfg):
    """konfigurasi objek yang akan diangkat"""
    
    semantics: list = [("class", "YcbObject")]

    spawn: sim_utils.UsdFileCfg = sim_utils.UsdFileCfg(
        usd_path=f"/home/rslab/ur5e_pickplace/ur5e_pickplace/source/ur5e_pickplace/ur5e_pickplace/008_pudding_box_google_16k/008_pudding_box/pudding_box/pudding.usd",
        scale=(0.05, 0.05, 0.05),
        rigid_props=RigidBodyPropertiesCfg(
            rigid_body_enabled=True,
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=1,
            max_angular_velocity=1000.0,
            max_linear_velocity=1000.0,
            max_depenetration_velocity=5.0,
            disable_gravity=False,
        )
    )

@configclass
class CubeCfg(RigidObjectCfg):
    """Konfigurasi untuk kubus yang akan diangkat."""
    semantics: list = [("class", "Cube")] 
    spawn: spawners.SpawnerCfg = spawners.CuboidCfg(
        size=(0.05, 0.05, 0.05),
        visible=True,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.1, 0.9)),
        physics_material=spawners.RigidBodyMaterialCfg(
            static_friction=0.8, 
            dynamic_friction=0.5
            # restitution=0.0
        ),
        mass_props= sim_utils.MassPropertiesCfg(
            mass=0.05
        ),
        rigid_props= RigidBodyPropertiesCfg(
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=1,
            max_angular_velocity=1000.0,
            max_linear_velocity=1000.0,
            max_depenetration_velocity=5.0,
            disable_gravity=False,
        ),
        collision_props= CollisionPropertiesCfg(
            collision_enabled=True,
            contact_offset=0.005,
            rest_offset=0.0
        )

    )
    
@configclass
class TargetCfg(RigidObjectCfg):
    """Konfigurasi untuk keranjang penempatan."""
    
    spawn: sim_utils.UsdFileCfg = sim_utils.UsdFileCfg(
        usd_path=f"/home/rslab/ur5e_pickplace/ur5e_pickplace/source/ur5e_pickplace/ur5e_pickplace/container.usd",
        scale=(0.8, 0.8, 0.8),
        rigid_props= RigidBodyPropertiesCfg(kinematic_enabled=True),
        collision_props=CollisionPropertiesCfg(collision_enabled=True)
    )

@configclass
class PickPlaceSceneCfg(InteractiveSceneCfg):
    """Definisi Asset Environment"""

    ground: AssetBaseCfg = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=spawners.GroundPlaneCfg()
    )
    robot: ArticulationCfg = UR5E_GRIPPER_CAMERA_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    # robot: ArticulationCfg = UR10_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot") 
    object: AssetBaseCfg = YcbObjectCfg(
        prim_path="{ENV_REGEX_NS}/YcbObject",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.0, -0.0, 0.01),
            rot=(1.0, 0.0, 0.0, 0.0)
        ) 
    )

    # target: AssetBaseCfg = TargetCfg(
    #     prim_path="{ENV_REGEX_NS}/Target",
    #     init_state=RigidObjectCfg.InitialStateCfg(
    #         pos=(0.5, 0.4, 0.0),
    #     ), 
    # )

    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0),
    )

@configclass
class ActionsCfg:
    """Mendefinisikan aksi yang bisa dilakukan agent."""
    arm_action: ActionTerm = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=["shoulder_pan_joint","shoulder_lift_joint","elbow_joint","wrist_1_joint","wrist_2_joint","wrist_3_joint"],
        scale=0.5,
    )
    
@configclass
class CommandsCfg:
    """Mendefinisikan goal (target) untuk robot."""

@configclass
class ObservationsCfg:
    """State Space Untuk Input Pada Neural Network"""
    @configclass
    class Policy(ObsGroup):
        
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        object_position = ObsTerm(func=observation.object_position_in_robot_root_frame)
        last_action = ObsTerm(func=mdp.last_action)
        def __post_init__(self):
            self.concatenate_terms = True
            self.enable_corruption = False

    policy: Policy = Policy()

@configclass
class RewardsCfg:
    """Reward terms untuk mencapai koordinat"""
    reaching_object_xy = RewTerm(
        func=rewards.reward_reaching_object_xy,
        weight=1.0,
        params={
            "object_cfg": SceneEntityCfg("object")
        }
    )
    reaching_object_z = RewTerm(
        func=rewards.reward_reaching_object_z,
        weight=1.0,
        params={
            "object_cfg": SceneEntityCfg("object")
        }
    )
    reaching_orientation = RewTerm(
        func=rewards.orientation_facing_reward,
        weight= 2.0
    )
    reach_success_bonus = RewTerm(
        func=rewards.object_reached_bonus,
        weight=100.0,
        params={
            "dist_threshold": 0.02, 
            "orientation_threshold": 0.95, 
            "eef_cfg": SceneEntityCfg("robot", body_ids=[6]), 
            "object_cfg": SceneEntityCfg("object"),
            "ideal_grasp_offset_z": 0.2,
        }
    )
    # energy_penalty = RewTerm(
    #     func=rewards.action_penalty, 
    #     weight=1.0, 
    #     params={"asset_cfg": SceneEntityCfg("robot")}
    # )
    # object_moved_penalty = RewTerm(
    #     func=rewards.object_moved_penalty, 
    #     weight=1.0, 
    #     params={
    #         "object_cfg": SceneEntityCfg("object"),
    #         "velocity_threshold": 0.01 
    #     }
    # )
    high_under_penalty =  RewTerm(
        func=rewards.high_minim,
        weight=-2.0,
        params={
            "eef_cfg": SceneEntityCfg("robot", body_ids=[6]), 
            "object_cfg": SceneEntityCfg("object"),
            "ideal_grasp_offset_z": 0.2,
        }
    )
    action_penalty = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-0.001,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )

@configclass
class TerminationsCfg:
    """Terminasi Episode Berbasis Waktu dan Keberhasilan"""
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    reach_success = DoneTerm(
        func=termination.object_reached,
        params={
            "dist_threshold": 0.02, 
            "orientation_threshold": 0.95, 
            "eef_cfg": SceneEntityCfg("robot", body_ids=[6]), 
            "object_cfg": SceneEntityCfg("object"),
            "ideal_grasp_offset_z": 0.2,
        }
    )

@configclass
class EventCfg:
    """Event untuk reset asset robot dan objek untuk setiap episode yang baru"""
    reset_robot_joints = EventTerm(
        func=events.reset_joints_absolute,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(
                name="robot", 
                joint_names=[
                    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", 
                    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"
                ]
            ),
            "dof_pos_range": (
                [-math.pi, -math.pi/2, -math.pi/2, -math.pi/2, 0.0, 0.0], 
                [math.pi, -math.pi/2, math.pi/2, -math.pi/2, 0.0, 0.0], 
            ),
            "dof_vel_range": (0.0, 0.0)
        }
    )
    reset_object_position = EventTerm(
        func=events.reset_root_state_uniform, 
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("object"),
            "pos_range": {"x": [-0.7, 0.7], "y": [-0.7, 0.7], "z": [0.05, 0.05]}
        }
    )

@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""
    # z_distance1 = CurrTerm(
    #     func=mdp.modify_reward_weight, params={"term_name": "reaching_object_z", "weight": 1.0, "num_steps": 12000}
    # )
    # z_distance2 = CurrTerm(
    #     func=mdp.modify_reward_weight, params={"term_name": "reaching_object_z", "weight": 2.0, "num_steps": 24000}
    # )
    # xy_distance = CurrTerm(
    #     func=mdp.modify_reward_weight, params={"term_name": "reaching_object_xy", "weight": 2.5, "num_steps": 36000}
    # )
    # alive_upt = CurrTerm(
    #     func=mdp.modify_reward_weight, params={"term_name": "alive_penalty", "weight": -0.5, "num_steps": 36000}
    # )

@configclass
class Ur5ePickplaceEnvCfg(ManagerBasedRLEnvCfg):
    scene: PickPlaceSceneCfg = PickPlaceSceneCfg(
        num_envs=1024, 
        env_spacing=2.5,
        replicate_physics=True
    )
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    commands: CommandsCfg = CommandsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.sim.dt = 1/60.0
        self.decimation = 2
        self.sim.render_interval = self.decimation
        self.episode_length_s = 20.0