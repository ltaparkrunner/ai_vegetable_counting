import os
import cv2
import xml.etree.ElementTree as ET

# --- НАСТРОЙКИ ---
INPUT_XML = "annotations_tiled.xml"
INPUT_IMAGES_DIR = "potato_piles"

OUTPUT_XML = "annotations_resized.xml"
OUTPUT_IMAGES_DIR = "potato_piles_resized2"

SCALE = 0.5  # Во сколько раз уменьшить (0.5 = в 2 раза меньше по ширине и высоте)
# -----------------

os.makedirs(OUTPUT_IMAGES_DIR, exist_ok=True)

tree = ET.parse(INPUT_IMAGES_DIR + "/" + INPUT_XML)
root = tree.getroot()

def scale_coords_str(coords_str, scale):
    # Формат CVAT: "x1,y1;x2,y2;..."
    points = coords_str.strip().split(";")
    new_points = []
    for pt in points:
        if not pt:
            continue
        x, y = map(float, pt.split(","))
        new_points.append(f"{x * scale:.2f},{y * scale:.2f}")
    return ";".join(new_points)

for image_tag in root.findall("image"):
    img_name = image_tag.get("name")
    img_path = os.path.join(INPUT_IMAGES_DIR, img_name)
    
    if not os.path.exists(img_path):
        print(f"Пропущено (файл не найден): {img_name}")
        continue

    # 1. Сжимаем изображение
    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    if(h <= 448 and w <=448):
        new_w, new_h = int(w * SCALE), int(h * SCALE)
        
        resized_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(OUTPUT_IMAGES_DIR, img_name), resized_img)

        # 2. Обновляем размеры картинки в XML
        image_tag.set("width", str(new_w))
        image_tag.set("height", str(new_h))

        # 3. Пересчитываем точки (<points>) и полигоны (<polygon>)
        for shape in image_tag.findall("points") + image_tag.findall("polygon") + image_tag.findall("polyline"):
            old_pts = shape.get("points")
            if old_pts:
                shape.set("points", scale_coords_str(old_pts, SCALE))

        # 4. Пересчитываем прямоугольники (<box>), если они есть
        for box in image_tag.findall("box"):
            for attr in ["xtl", "ytl", "xbr", "ybr"]:
                val = float(box.get(attr))
                box.set(attr, f"{val * SCALE:.2f}")
    else: 
        root.remove(image_tag)

# Сохраняем новый XML
tree.write(OUTPUT_IMAGES_DIR+ "/" + OUTPUT_XML, encoding="utf-8", xml_declaration=True)
print("Готово! Изображения и XML успешно пересчитаны.")
