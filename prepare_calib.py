import os
import glob
import cv2

SRC_DIR = "potato_piles"
OUT_DIR = os.path.expanduser("~/wrk/myproj/orangepi4a/docker_images_v1.8.x/docker_data/calib_imgs")
TARGET_SIZE = 512

os.makedirs(OUT_DIR, exist_ok=True)
img_paths = sorted(glob.glob(os.path.join(SRC_DIR, "*.*")))
valid_ext = (".jpg", ".jpeg", ".png")
img_paths = [p for p in img_paths if p.lower().endswith(valid_ext)]

dataset_lines = []

for idx, path in enumerate(img_paths):
    img = cv2.imread(path)
    if img is None:
        continue
    h, w = img.shape[:2]

    # 1. Если сторона меньше 512 — дополняем чёрным справа/снизу (сохраняя масштаб 1:1)
    pad_b = max(0, TARGET_SIZE - h)
    pad_r = max(0, TARGET_SIZE - w)
    if pad_b > 0 or pad_r > 0:
        img = cv2.copyMakeBorder(img, 0, pad_b, 0, pad_r, cv2.BORDER_CONSTANT, value=(0, 0, 0))

    # 2. Если сторона больше 512 — берём центральный кроп 512x512
    h, w = img.shape[:2]
    y0 = (h - TARGET_SIZE) // 2
    x0 = (w - TARGET_SIZE) // 2
    crop = img[y0:y0 + TARGET_SIZE, x0:x0 + TARGET_SIZE]

    out_name = f"calib_{idx:03d}.jpg"
    out_path = os.path.join(OUT_DIR, out_name)
    cv2.imwrite(out_path, crop, [cv2.IMWRITE_JPEG_QUALITY, 98])
    
    # Путь внутри Docker-контейнера
    dataset_lines.append(f"/workspace/calib_imgs/{out_name}")

dataset_txt = os.path.join(os.path.dirname(OUT_DIR), "dataset.txt")
with open(dataset_txt, "w") as f:
    f.write("\n".join(dataset_lines) + "\n")

print(f"✅ Подготовлено {len(dataset_lines)} калибровочных кадров 512x512.")
print(f"📄 Список сохранён в: {dataset_txt}")
