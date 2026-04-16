# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

"""
Konfigurasi RSL-RL PPO untuk task UR5e Pick-and-Place.
Disesuaikan dari config CartPole standar untuk task yang lebih kompleks.
"""

@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Konfigurasi Runner PPO RSL-RL."""
    
    
    num_steps_per_env = 24 
    max_iterations = 2000   
    save_interval = 100      
    experiment_name = "UR5e_PickPlace_RSL" 
    empirical_normalization = True

    clip_action = 1.0
    clip_reward = 200.0
    
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[256,256],  
        critic_hidden_dims=[256,256], 
        activation="elu",
    )
    
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        
        num_learning_epochs=8,   
        num_mini_batches=4,  
        
        learning_rate=3e-4, 
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01, 
        max_grad_norm=1.0,
    )