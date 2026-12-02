import xml.etree.ElementTree as ET
from pathlib import Path
import cv2

XML_IN = "annotations.xml"
XML_OUT = "annotations_tiled.xml"
IMAGES_DIR = Path("potato_piles")
TARGET_NAME = "img96.jpg"
print(str(IMAGES_DIR / XML_IN))
tree = ET.parse(str(IMAGES_DIR / XML_IN))
root = tree.getroot()

for image_tag in list(root.findall("image")):
    name_attr = image_tag.get("name")
    if Path(name_attr).name != TARGET_NAME:
        continue

    img_path = IMAGES_DIR / TARGET_NAME
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]  # 920 x 1390

    # Собираем все точки из <points>
    all_points = []
    for pts_tag in image_tag.findall("points"):
        label = pts_tag.get("label", "potato")
        for pair in pts_tag.get("points").strip().split(";"):
            if "," in pair:
                x_s, y_s = pair.split(",")
                all_points.append((float(x_s), float(y_s), label))

    # Разрезаем 2x2 на 4 фрагмента по 695x460 (все помещаются в 768x768)
    mid_x, mid_y = w // 2, h // 2
    tiles = [
        (0, 0, mid_x, mid_y),
        (mid_x, 0, w, mid_y),
        (0, mid_y, mid_x, h),
        (mid_x, mid_y, w, h),
    ]

    max_id = max(int(el.get("id", 0)) for el in root.findall("image"))

    for idx, (x0, y0, x1, y1) in enumerate(tiles):
        tile_img = img[y0:y1, x0:x1]
        tile_filename = f"img96_part{idx}.jpg"
        cv2.imwrite(str(IMAGES_DIR / tile_filename), tile_img)

        new_img_tag = ET.Element("image", {
            "id": str(max_id + idx + 1),
            "name": tile_filename,
            "width": str(x1 - x0),
            "height": str(y1 - y0),
        })

        tile_pts = [
            f"{x - x0:.2f},{y - y0:.2f}"
            for (x, y, _) in all_points
            if x0 <= x < x1 and y0 <= y < y1
        ]
        if tile_pts:
            ET.SubElement(new_img_tag, "points", {
                "label": all_points[0][2],
                "occluded": "0",
                "points": ";".join(tile_pts),
            })
        root.append(new_img_tag)

    # Удаляем исходный тег img96.jpg из XML (и при желании переименуйте исходный файл)
    root.remove(image_tag)
    img_path.rename(IMAGES_DIR / f"{TARGET_NAME}.bak")
    break

ET.indent(tree, space="  ")
tree.write(str(IMAGES_DIR / XML_OUT), encoding="utf-8", xml_declaration=True)
print(f"Готово! Создано 4 тайла (695x460) и сохранён {str(IMAGES_DIR / XML_OUT)}")
