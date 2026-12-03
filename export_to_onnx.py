import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
# os.environ["TIDL_RT_AVX_REF"] = "1"
os.environ["SOC"] = "am67a"
import shutil
import cv2
import numpy as np
import torch
import torch.nn as nn
import onnx
from onnxsim import simplify
import onnxruntime as rt
from train_resnet_native import PotatoResNetCounter
from pathlib import Path

MODEL_PATH = "potato_resnet18_native_gpu.pth"
ONNX_PATH = "potato_counter.onnx"
ARTIFACTS_DIR = "./model_artifacts"
# TIDL_TOOLS_PATH = "./edgeai-tidl-tools/tools/J722S/tidl_tools"  # укажите реальный путь к tidl_tools 11.02
TIDL_TOOLS_PATH = os.environ.get(
    "TIDL_TOOLS_PATH",
#    "./edgeai-tidl-tools/tools/AM67A/tidl_tools"
    "./edgeai-tidl-tools/tools/J722S/tidl_tools"
)
IMAGES_DIR = "potato_piles_resized2"
NUM_CALIB = 5

# Выберите фиксированное разрешение, кратное pad_to_multiple (например, 32)
INPUT_H, INPUT_W = 224, 224

# 1. Экспорт в ONNX на CPU
model = PotatoResNetCounter().cpu()
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
# model.decoder[-1] = nn.Identity()
model.decoder[2] = nn.ReLU(inplace=True)
model.decoder[5] = nn.ReLU(inplace=True)
model.eval()

dummy_input = torch.randn(1, 3, INPUT_H, INPUT_W, device="cpu")
torch.onnx.export(
    model,
    dummy_input,
    ONNX_PATH,
    opset_version=11,
    input_names=["input"],
    output_names=["output"],
    do_constant_folding=True,
    export_params=True,
    dynamo=False,
)

# Упрощение графа (убирает лишние Shape/Slice/Concat, мешающие TIDL)
onnx_model = onnx.load(ONNX_PATH)
onnx_model.ir_version = 8
onnx_simp, check = simplify(onnx_model)
assert check, "ONNX simplification failed"
# Конвертируем оставшиеся узлы Constant в initializer (критично для TIDL 11.01!)
from onnx import numpy_helper
constants_to_remove = []
for node in onnx_simp.graph.node:
    if node.op_type == "Constant":
        for attr in node.attribute:
            if attr.name == "value":
                tensor = numpy_helper.to_array(attr.t)
                init = numpy_helper.from_array(tensor, name=node.output[0])
                onnx_simp.graph.initializer.append(init)
                constants_to_remove.append(node)

for node in constants_to_remove:
    onnx_simp.graph.node.remove(node)

# Полная очистка ведущего '/' во всех элементах графа (включая graph.input / graph.output)
def strip_slash(name: str) -> str:
    return name.lstrip("/")

for inp in onnx_simp.graph.input:
    inp.name = strip_slash(inp.name)
for out in onnx_simp.graph.output:
    out.name = strip_slash(out.name)
for node in onnx_simp.graph.node:
    node.name = strip_slash(node.name)
    for i in range(len(node.input)):
        node.input[i] = strip_slash(node.input[i])
    for i in range(len(node.output)):
        node.output[i] = strip_slash(node.output[i])
for val in list(onnx_simp.graph.value_info) + list(onnx_simp.graph.initializer):
    val.name = strip_slash(val.name)

# Обязательный пересчёт форм и типов тензоров перед подачей в TIDL
onnx_simp = onnx.shape_inference.infer_shapes(onnx_simp)
onnx.checker.check_model(onnx_simp)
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
)[:NUM_CALIB]

calibration_images = [preprocess(p) for p in calib_files]

# 3. Компиляция под C7x-MMA (J722S / AM67A)
shutil.rmtree(ARTIFACTS_DIR, ignore_errors=True)
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

compile_options = {
    "tidl_tools_path": TIDL_TOOLS_PATH,
    "artifacts_folder": ARTIFACTS_DIR,
    "tensor_bits": 8,
    "accuracy_level": 1,
    "debug_level": 0,
    "advanced_options:calibration_frames": NUM_CALIB,
    "advanced_options:calibration_iterations": 1,
    "advanced_options:bias_calibration": 0,
}

so = rt.SessionOptions()
so.intra_op_num_threads = 1
so.inter_op_num_threads = 1

sess = rt.InferenceSession(
    ONNX_PATH,
    providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
    provider_options=[compile_options, {}],
    sess_options=so,
)

input_name = sess.get_inputs()[0].name
for tensor in calibration_images:
    sess.run(None, {input_name: tensor})
del sess
print("Компиляция завершена. Артефакты сохранены в:", ARTIFACTS_DIR)
