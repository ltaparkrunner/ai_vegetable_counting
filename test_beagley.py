import os
import time
from pathlib import Path
import cv2
import numpy as np
# from scipy.ndimage import maximum_filter
import onnxruntime as rt

ONNX_PATH = "potato_counter.onnx"
ARTIFACTS_DIR = "./model_artifacts"
IMAGES_DIR = "./potato_piles_resized2"
OUT_DIR = "./results_beagley"
INPUT_H, INPUT_W = 224, 224
DENSITY_SCALE = 100.0  # Укажите точное значение DENSITY_SCALE из train_resnet_native.py

os.makedirs(OUT_DIR, exist_ok=True)

# 1. Инициализация сессии TIDL (C7x-MMA)
runtime_options = {
    "artifacts_folder": "/root/potato_test/model_artifacts",
    "debug_level": 3,
}

sess = rt.InferenceSession(
    ONNX_PATH,
    providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
    provider_options=[runtime_options, {}],
)
input_name = sess.get_inputs()[0].name

mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
files = sorted(p for p in Path(IMAGES_DIR).iterdir() if p.suffix.lower() in IMAGE_EXTS)

for idx, img_path in enumerate(files, 1):
    orig_img = cv2.imread(str(img_path))
    if orig_img is None:
        continue

    # Препроцессинг под статический вход 224x224
    resized = cv2.resize(orig_img, (INPUT_W, INPUT_H))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = np.transpose((rgb - mean) / std, (2, 0, 1))[None, ...]

    # Замер чистого времени инференса на ускорителе
    t0 = time.perf_counter()
    density_map = sess.run(None, {input_name: tensor})[0]
    dt_ms = (time.perf_counter() - t0) * 1000.0

    # Интегральный подсчет
    d_map = density_map.squeeze()
    count = float(d_map.sum()) / DENSITY_SCALE

    # Визуализация пиков и тепловой карты
    d_map_full = cv2.resize(d_map, (INPUT_W, INPUT_H))
    d_map_norm = cv2.normalize(d_map_full, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heatmap = cv2.applyColorMap(d_map_norm, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(resized, 0.72, heatmap, 0.28, 0)

   # peaks = (d_map == maximum_filter(d_map, size=3)) & (d_map > (d_map.max() * 0.15))

    # Стало (полный аналог maximum_filter с окном 3x3 через OpenCV):
    local_max = cv2.dilate(d_map, np.ones((3, 3), np.uint8))
    peaks = (d_map == local_max) & (d_map > (d_map.max() * 0.15))

    ys, xs = np.where(peaks)
    for x, y in zip(xs, ys):
        cx, cy = int(x * 8 + 4), int(y * 8 + 4)
        cv2.circle(overlay, (cx, cy), 3, (0, 255, 0), -1)

    cv2.putText(
        overlay, f"Count: {round(count)} ({dt_ms:.1f} ms)", (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
    )
    cv2.imwrite(os.path.join(OUT_DIR, f"res_{img_path.name}"), overlay)

    print(f"{idx:2d}. {img_path.name:<15} | {orig_img.shape[1]}x{orig_img.shape[0]:<4} | "
          f"Count: {round(count):2d} ({count:5.2f}) | {dt_ms:5.1f} ms")
