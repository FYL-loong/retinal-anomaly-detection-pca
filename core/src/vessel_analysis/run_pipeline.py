"""加载已固定的血管网络。分割与填充算法见血管/vessel_ops.py。"""

import torch
from .vessel_net import VesselSegNet


def load_model(model_path, device):
    model = VesselSegNet()
    state = torch.load(model_path, map_location=device, weights_only=True)
    state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    model.load_state_dict(state)
    model.to(device).eval()
    return model
