# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.assets.articulation import ArticulationCfg
import isaaclab.sim as sim_utils
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg, ArticulationRootPropertiesCfg, CollisionPropertiesCfg
import math
"""
File ini HANYA mendefinisikan properti dari aset UR5e,
bukan di mana atau bagaimana ia di-spawn.
['base_link', 'world', 'shoulder_link', 'base', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link', 'ee_link']
"""

UR5E_GRIPPER_CAMERA_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"/home/rslab/ur5e_pickplace/ur5e_pickplace/source/ur5e_pickplace/ur5e_pickplace/tasks/ur5e.usd",
        activate_contact_sensors=True,
        rigid_props= RigidBodyPropertiesCfg(
            rigid_body_enabled=True,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, 
            solver_position_iteration_count=8, 
            solver_velocity_iteration_count=0
        )
    ),
    prim_path="/World/ur5e",
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "shoulder_pan_joint": 0, 
            "shoulder_lift_joint": -math.pi / 2,
            "elbow_joint": 0.0, 
            "wrist_1_joint": -math.pi / 2,
            "wrist_2_joint": 0.0, 
            "wrist_3_joint": 0.0,
        },
    ),
    actuators={
        "size1": ImplicitActuatorCfg(
            joint_names_expr=["shoulder_pan_joint",
                              "shoulder_lift_joint",
                              "elbow_joint"
                              ],
            # effort_limit=10.0,
            # velocity_limit=4.0,
            effort_limit_sim= 150.0,
            velocity_limit_sim=1.57,   
            stiffness= 600.0,
            damping= 30.0,  
        ),
        "size3": ImplicitActuatorCfg(
            joint_names_expr=["wrist_1_joint",
                              "wrist_2_joint",
                              "wrist_3_joint"
                              ],
            # effort_limit=10.0,
            # velocity_limit=4.0,
            effort_limit_sim= 28.0,
            velocity_limit_sim=1.57,   
            stiffness= 600.0,
            damping= 30.0,  
        ),
    },
)
