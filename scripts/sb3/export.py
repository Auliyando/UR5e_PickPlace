import torch as th
import numpy as np
import onnx
import onnxruntime as ort
from typing import Tuple
from stable_baselines3 import PPO
from stable_baselines3.common.policies import BasePolicy

class OnnxableSB3Policy(th.nn.Module):
    def __init__(self, policy: BasePolicy):
        super().__init__()
        self.policy = policy

    def forward(self, observation: th.Tensor) -> th.Tensor:
        """
        Fungsi ini akan dipanggil saat inference ONNX.
        Di Isaac Sim, biasanya kita cuma butuh 'action' untuk menggerakkan robot.
        """
        return self.policy._predict(observation, deterministic=True)
try:
    path_model = "/home/rslab/ur5e_pickplace/logs/sb3/Template-Ur5e-Pickplace-v0/2026-02-12_20-10-04/model.zip"
    model = PPO.load(path_model, device="cpu")
    print(f"✅ Model {path_model} berhasil di-load!")
except FileNotFoundError:
    print(f"❌ File {path_model} nggak ketemu. Cek lagi path-nya ya!")
    exit()

onnx_policy = OnnxableSB3Policy(model.policy)
observation_size = model.observation_space.shape

dummy_input = th.randn(1, *observation_size)
onnx_filename = "model__3v0.onnx"

th.onnx.export(
    onnx_policy,
    dummy_input,
    onnx_filename,
    opset_version=17,
    input_names=["input_obs"],      
    output_names=["output_action"], 
    dynamic_axes={                 
        "input_obs": {0: "batch_size"},
        "output_action": {0: "batch_size"},
    }
)
print(f"🚀 Berhasil! Model ONNX disimpan sebagai: {onnx_filename}")

ort_sess = ort.InferenceSession(onnx_filename)

test_obs = np.zeros((1, *observation_size)).astype(np.float32)

onnx_outputs = ort_sess.run(None, {"input_obs": test_obs})
onnx_action = onnx_outputs[0]

with th.no_grad():
    sb3_action, _ = model.predict(test_obs, deterministic=True)

print("\n--- HASIL PERBANDINGAN ---")
print(f"Output ONNX: {onnx_action}")
print(f"Output SB3 : {sb3_action}")

diff = np.max(np.abs(onnx_action - sb3_action))
if diff < 1e-5:
    print(f"✅ Mantap, Aul! Hasilnya identik (Selisih: {diff:.2e})")
else:
    print(f"⚠️ Ada selisih dikit nih: {diff:.2e}. Tapi biasanya wajar karena presisi float.")