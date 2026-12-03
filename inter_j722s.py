import time
import cv2
import numpy as np
import onnxruntime as rt

ONNX_PATH = "potato_counter.onnx"
ARTIFACTS_DIR = "./model_artifacts"
IMAGE_PATH = "potatoes_2_resized.jpg"
OUTPUT_IMAGE_PATH = "calib1_detected.jpg"
INPUT_H, INPUT_W = 512, 512

def preprocess(img_bgr: np.ndarray) -> np.ndarray:
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (INPUT_W, INPUT_H)).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std
    return np.transpose(img, (2, 0, 1))[None, ...]  # (1, 3, 768, 768)

def extract_peaks(density_map_2d: np.ndarray, orig_w: int, orig_h: int,
                  min_distance: int = 3, threshold_rel: float = 0.2) -> list[tuple[int, int]]:
    """Finds local peaks in the 96x96 density map and scales them to original image size."""
    max_val = float(density_map_2d.max())
    if max_val <= 0:
        return []

    # Local maximum filter using morphological dilation (pure OpenCV, fast on ARM)
    kernel_size = 2 * min_distance + 1
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    local_max = (density_map_2d == cv2.dilate(density_map_2d, kernel))

    # Filter out background noise below threshold
    peaks_mask = local_max & (density_map_2d > max_val * threshold_rel)
    ys, xs = np.where(peaks_mask)

    map_h, map_w = density_map_2d.shape
    scale_x = orig_w / map_w
    scale_y = orig_h / map_h

    points = []
    for x, y in zip(xs, ys):
        px = int((x + 0.5) * scale_x)
        py = int((y + 0.5) * scale_y)
        points.append((px, py))
    return points

# 1. Load original image
orig_img = cv2.imread(IMAGE_PATH)
if orig_img is None:
    raise FileNotFoundError(f"Could not open image: {IMAGE_PATH}")
orig_h, orig_w = orig_img.shape[:2]

# 2. Initialize C7x-MMA session
runtime_options = {
    "artifacts_folder": ARTIFACTS_DIR,
}
sess = rt.InferenceSession(
    ONNX_PATH,
    providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
    provider_options=[runtime_options, {}],
)

input_name = sess.get_inputs()[0].name
input_tensor = preprocess(orig_img)

# Warmup
_ = sess.run(None, {input_name: input_tensor})

# 3. Run inference
t0 = time.perf_counter()
outputs = sess.run(None, {input_name: input_tensor})
elapsed_ms = (time.perf_counter() - t0) * 1000.0

density_map = outputs[0][0, 0]  # Shape: (96, 96)
integral_count = float(np.sum(density_map))

# 4. Extract potato coordinates & draw points
points = extract_peaks(density_map, orig_w, orig_h, min_distance=2, threshold_rel=0.2)

vis_img = orig_img.copy()
for (px, py) in points:
    # Draw a bright green dot with a dark outline for visibility
    cv2.circle(vis_img, (px, py), radius=6, color=(0, 0, 0), thickness=-1)
    cv2.circle(vis_img, (px, py), radius=4, color=(0, 255, 0), thickness=-1)

# Add summary text overlay
label = f"Density sum: {integral_count:.1f} | Peaks: {len(points)} | {elapsed_ms:.1f} ms"
cv2.putText(vis_img, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
cv2.imwrite(OUTPUT_IMAGE_PATH, vis_img)

print(f"Density integral count: {integral_count:.2f}")
print(f"Detected peak points:   {len(points)}")
print(f"C7x-MMA inference time: {elapsed_ms:.2f} ms")
print(f"Saved annotated image:  {OUTPUT_IMAGE_PATH}")
