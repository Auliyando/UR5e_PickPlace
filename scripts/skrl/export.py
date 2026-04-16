import torch
import torch.nn as nn
import os
import sys
import numpy as np

# Import komponen dasar skrl
try:
    from skrl.models.torch import Model, GaussianMixin
except ImportError:
    print("❌ Library 'skrl' belum terinstall. Lakukan: pip install skrl")
    sys.exit(1)

try:
    import gymnasium as gym
except ImportError:
    import gym 

# ==========================================
# 🔧 KONFIGURASI
# ==========================================

CHECKPOINT_PATH = "/home/rslab/ur5e_pickplace/logs/skrl/ur5e_pickplace/2026-01-28_11-14-46_ppo_torch/checkpoints/best_agent.pt"
NUM_OBSERVATIONS = 21  
NUM_ACTIONS = 6        
OUTPUT_FILENAME = "ur5_policy_fixed.onnx"

# ==========================================
# 🧠 DEFINISI MODEL (STRUKTUR DIPERBAIKI)
# ==========================================

class Policy(GaussianMixin, Model):
    def __init__(self, observation_space, action_space, device, clip_actions=False,
                 clip_log_std=True, min_log_std=-20, max_log_std=2):
        Model.__init__(self, observation_space, action_space, device)
        GaussianMixin.__init__(self, clip_actions, clip_log_std, min_log_std, max_log_std)

        # --- PERBAIKAN STRUKTUR ---
        # Mengikuti error log: "net_container" dan "policy_layer"
        
        # 1. net_container (Hidden Layers)
        # Sesuai config: [256, 256] + ELU
        self.net_container = nn.Sequential(
            nn.Linear(self.num_observations, 256), # Index 0
            nn.ELU(),                              # Index 1
            nn.Linear(256, 256),                   # Index 2
            nn.ELU()                               # Index 3
        )

        # 2. policy_layer (Output Action)
        self.policy_layer = nn.Linear(256, self.num_actions)

        # 3. value_layer (Critic Output)
        # Kita definisikan biar ga error saat load_state_dict, tapi ga dipake export
        self.value_layer = nn.Linear(256, 1)

        # Parameter Log Std
        self.log_std_parameter = nn.Parameter(torch.zeros(self.num_actions))

    def compute(self, inputs, role):
        # Alur Maju: Input -> net_container -> policy_layer
        x = self.net_container(inputs["states"])
        return self.policy_layer(x), self.log_std_parameter, {}

class OnnxWrapper(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy
        
    def forward(self, x):
        action_mean, _, _ = self.policy.compute({"states": x}, role="policy")
        return action_mean

# ==========================================
# 🚀 PROSES EXPORT
# ==========================================

def main():
    device = torch.device("cpu")
    print(f"📂 Target Checkpoint: {CHECKPOINT_PATH}")

    if not os.path.exists(CHECKPOINT_PATH):
        print("❌ ERROR: File checkpoint tidak ditemukan!")
        return

    # Init Dummy Space
    try:
        dummy_obs_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(NUM_OBSERVATIONS,), dtype=np.float32)
        dummy_act_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(NUM_ACTIONS,), dtype=np.float32)
        
        model = Policy(dummy_obs_space, dummy_act_space, device)
        model.to(device)
    except Exception as e:
        print(f"❌ Error inisialisasi model: {e}")
        return

    # Load Weights
    try:
        print("⏳ Memuat bobot...")
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
        
        weights = None
        if 'policy' in checkpoint:
            weights = checkpoint['policy']
        elif 'network' in checkpoint:
            weights = checkpoint['network']
        elif 'state_dict' in checkpoint:
            weights = checkpoint['state_dict']
        else:
            weights = checkpoint

        # --- TRIK LOAD TOLERAN ---
        # Kita pakai strict=False supaya key 'value_layer' tidak harus sempurna
        # Tapi karena kita sudah definisikan value_layer di class, harusnya aman.
        model.load_state_dict(weights, strict=True) 
        model.eval()
        print("✅ Model berhasil dimuat! Struktur COCOK.")

    except RuntimeError as e:
        print("\n❌ MASIH ADA SIZE MISMATCH!")
        print(f"Detail: {e}")
        return

    # Export ONNX
    print("⏳ Sedang export ke ONNX...")
    dummy_input = torch.randn(1, NUM_OBSERVATIONS, device=device)
    wrapper = OnnxWrapper(model)

    try:
        torch.onnx.export(
            wrapper,
            dummy_input,
            OUTPUT_FILENAME,
            export_params=True,
            opset_version=11,
            do_constant_folding=True,
            input_names=['obs'],
            output_names=['action'],
            dynamic_axes={'obs': {0: 'batch_size'}, 'action': {0: 'batch_size'}}
        )
        print(f"\n🎉 SUKSES! Model tersimpan: {os.path.abspath(OUTPUT_FILENAME)}")
        print("👉 Masukkan file ini ke folder ROS 2 kamu.")
        
    except Exception as e:
        print(f"❌ Error saat export ONNX: {e}")

if __name__ == "__main__":
    main()