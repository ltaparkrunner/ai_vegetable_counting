import os
import shutil
import cv2
import numpy as np
import torch
import onnx
from onnxsim import simplify
import onnxruntime as rt
from train_resnet_native import PotatoResNetCounter
from pathlib import Path

MODEL_PATH = "potato_resnet18_native.pth"
ONNX_PATH = "potato_counter.onnx"
ARTIFACTS_DIR = "./model_artifacts"
TIDL_TOOLS_PATH = "./edgeai-tidl-tools/tools/J722S/tidl_tools"  # укажите реальный путь к tidl_tools 11.02
IMAGES_DIR = "potato_piles"

# Выберите фиксированное разрешение, кратное pad_to_multiple (например, 32)
INPUT_H, INPUT_W = 480, 640

# 1. Экспорт в ONNX на CPU
model = PotatoResNetCounter().cpu()
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

dummy_input = torch.randn(1, 3, INPUT_H, INPUT_W, device="cpu")
torch.onnx.export(
    model,
    dummy_input,
    ONNX_PATH,
    opset_version=13,
    input_names=["input"],
    output_names=["output"],
    do_constant_folding=True,
    dynamo=False
)

# Упрощение графа (убирает лишние Shape/Slice/Concat, мешающие TIDL)
onnx_model = onnx.load(ONNX_PATH)
onnx_model.ir_version = 9
onnx_simp, check = simplify(onnx_model)
assert check, "ONNX simplification failed"
onnx.save(onnx_simp, ONNX_PATH)

# 2. Подготовка реальных калибровочных изображений (минимум 20 шт.)
def preprocess(img_path: str) -> np.ndarray:
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (INPUT_W, INPUT_H)).astype(np.float32) / 255.0
    # Вставьте ту же нормализацию (mean/std), что в train_resnet_native.py!
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std
    return np.transpose(img, (2, 0, 1))[None, ...]  # (1, 3, H, W)


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
images_dir = Path(IMAGES_DIR)

# Collect all image file paths as sorted strings
calib_files = sorted(
    str(p) for p in images_dir.iterdir()
    if p.is_file() and p.suffix.lower() in IMAGE_EXTS
)

#calib_files = ["calib1.jpg", "calib2.jpg"]  # список из >= 20 фото
calibration_images = [preprocess(p) for p in calib_files]

# 3. Компиляция под C7x-MMA (J722S / AM67A)
shutil.rmtree(ARTIFACTS_DIR, ignore_errors=True)
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

compile_options = {
    "tidl_tools_path": TIDL_TOOLS_PATH,
    "artifacts_folder": ARTIFACTS_DIR,
    "tensor_bits": 8,  # если сумма плотности будет плавать, замените на 16
    "accuracy_level": 1,
    "advanced_options:calibration_frames": len(calibration_images),
    "advanced_options:calibration_iterations": 10,
}

sess = rt.InferenceSession(
    ONNX_PATH,
    providers=["TIDLCompilationProvider"],
    provider_options=[compile_options],
    sess_options=rt.SessionOptions(),
)

input_name = sess.get_inputs()[0].name
for tensor in calibration_images:
    sess.run(None, {input_name: tensor})

print("Компиляция завершена. Артефакты сохранены в:", ARTIFACTS_DIR)
