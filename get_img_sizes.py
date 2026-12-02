import os
import cv2
import xml.etree.ElementTree as ET

# --- НАСТРОЙКИ ---
INPUT_XML = "annotations.xml"
INPUT_IMAGES_DIR = "potato_piles"

tree = ET.parse(INPUT_IMAGES_DIR + "/" + INPUT_XML)
root = tree.getroot()

for image_tag in root.findall("image"):
    img_name = image_tag.get("name")
    img_path = os.path.join(INPUT_IMAGES_DIR, img_name)
    
    if not os.path.exists(img_path):
        print(f"Пропущено (файл не найден): {img_name}")
        continue

    # 1. Сжимаем изображение
    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    print(f"{img_name}: {h}x{w}")

