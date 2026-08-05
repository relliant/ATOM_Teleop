import hashlib
import os
from typing import Dict

import numpy as np
import torch
from rich import print

try:
    import onnxruntime as ort
except ImportError:
    ort = None


class OnnxPolicyWrapper:
    def __init__(self, session, input_name, output_index=0):
        self.session = session
        self.input_name = input_name
        self.output_index = output_index

    def __call__(self, obs_tensor: torch.Tensor) -> torch.Tensor:
        if isinstance(obs_tensor, torch.Tensor):
            obs_np = obs_tensor.detach().cpu().numpy()
        else:
            obs_np = np.asarray(obs_tensor, dtype=np.float32)
        outputs = self.session.run(None, {self.input_name: obs_np})
        result = outputs[self.output_index]
        if not isinstance(result, np.ndarray):
            result = np.asarray(result, dtype=np.float32)
        return torch.from_numpy(result.astype(np.float32))


def load_onnx_policy(policy_path: str, device: str) -> OnnxPolicyWrapper:
    if ort is None:
        raise ImportError("onnxruntime is required for ONNX policy inference but is not installed.")
    providers = []
    available = ort.get_available_providers()
    if device.startswith("cuda"):
        if "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
        else:
            print("CUDAExecutionProvider not available in onnxruntime; falling back to CPUExecutionProvider.")
    providers.append("CPUExecutionProvider")
    session = ort.InferenceSession(policy_path, providers=providers)
    input_name = session.get_inputs()[0].name
    print(f"ONNX policy loaded from {policy_path} using providers: {session.get_providers()}")
    return OnnxPolicyWrapper(session, input_name)


def build_proprio_output_path(policy_path: str, file_name: str) -> str:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sim_pkl_root = os.path.join(repo_root, "sim_pkl")
    model_dir = os.path.dirname(os.path.abspath(policy_path))

    relative_model_dir = os.path.relpath(model_dir, repo_root)
    if relative_model_dir.startswith(".."):
        relative_model_dir = model_dir.lstrip(os.sep)

    target_dir = os.path.join(sim_pkl_root, relative_model_dir)
    os.makedirs(target_dir, exist_ok=True)
    return os.path.join(target_dir, file_name)


def sha256_file(file_path: str) -> str:
    digest = hashlib.sha256()
    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_onnx_model(policy_path: str) -> Dict[str, object]:
    if ort is None:
        raise ImportError("onnxruntime is required to inspect ONNX models but is not installed.")
    session = ort.InferenceSession(policy_path, providers=["CPUExecutionProvider"])
    input_meta = session.get_inputs()[0]
    output_meta = session.get_outputs()[0]
    return {
        "input_name": input_meta.name,
        "input_shape": list(input_meta.shape),
        "output_name": output_meta.name,
        "output_shape": list(output_meta.shape),
        "providers": session.get_providers(),
    }
