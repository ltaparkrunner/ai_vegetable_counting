import torch
from train_resnet_native import PotatoResNetCounter

model = PotatoResNetCounter()
model.load_state_dict(torch.load("potato_resnet18_native_gpu.pth", map_location="cpu"))
model.eval()

H, W = 512, 512
dummy_input = torch.randn(1, 3, H, W)

torch.onnx.export(
    model,
    dummy_input,
    "potato_counter.onnx",
    opset_version=12,
    input_names=["input"],
    output_names=["density_map"],
    do_constant_folding=True,
    dynamo=False  # <-- Отключаем новый экспортёр, используем стабильный TorchScript-экспорт
)
print("✅ Готово: potato_counter.onnx")
