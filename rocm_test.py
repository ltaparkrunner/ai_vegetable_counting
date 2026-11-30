import os
# os.environ["MIOPEN_FIND_MODE"] = "2"
# os.environ["HSA_ENABLE_SDMA"] = "0"
# os.environ["PYTORCH_HIP_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)
if not torch.cuda.is_available():
    print("⚙️ GPU не найден. Используем CPU.")

try:
    print("enter cuda try")
    name = torch.cuda.get_device_name(0)
    print("device name: ", name)
    x = torch.randn(1, 3, 32, 32, device="cuda")
    conv = nn.Conv2d(3, 8, 3).to("cuda")
    _ = conv(x)
    torch.cuda.synchronize()
    print(f"⚙️ GPU проверен и работает: {name}")
except Exception as e:
    print(f"⚠️ Ошибка GPU ({e}). Переключаемся на CPU.")

