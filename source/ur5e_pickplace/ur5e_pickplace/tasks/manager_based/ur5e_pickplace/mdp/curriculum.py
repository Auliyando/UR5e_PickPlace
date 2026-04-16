"""
Fungsi-fungsi kurikulum untuk environment UR5e Pick-and-Place.

Fungsi ini secara bertahap akan meningkatkan kesulitan environment
dengan memperluas area spawn objek seiring berjalannya training.
"""

from isaaclab.envs import ManagerBasedRLEnv

def modify_object_spawn_area(env: ManagerBasedRLEnv, term_name: str, update_period: int):
    """
    Mengubah parameter 'pos_range' dari sebuah EventTerm bernama 'term_name'.

    Kurikulum ini memiliki 3 tahap kesulitan berdasarkan progres training.
    """
    progress = env.curriculum_manager.get_progress()

    event_term_cfg = env.event_manager.get_term_cfg(term_name)
    
    if progress < 0.4:
        easy_range = {"x": [0.5, 0.5], "y": [-0.3, -0.3], "z": [0.1, 0.1]}
        event_term_cfg.params["pos_range"] = easy_range

    elif progress < 0.8:
        medium_range = {"x": [0.45, 0.55], "y": [-0.35, -0.25], "z": [0.1, 0.1]}
        event_term_cfg.params["pos_range"] = medium_range
        
    else:
        hard_range = {"x": [0.4, 0.6], "y": [-0.4, -0.2], "z": [0.1, 0.1]}
        event_term_cfg.params["pos_range"] = hard_range