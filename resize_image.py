import cv2

img = cv2.imread("potatoes_2.jpg")
h, w = img.shape[:2]

# Resize to 50% (change 0.5 to 0.25 if it's a huge 4K/8K photo)
scale = 0.5
resized = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

cv2.imwrite("potatoes_2_resized.jpg", resized)
print(f"Done: {w}x{h} -> {resized.shape[1]}x{resized.shape[0]}")
