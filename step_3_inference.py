"""
Step 3: Run compactnet.mxq on NPU over imagenet_val20 and report accuracy.
Preprocessing: 240x240, ImageNet normalization, HWC→CHW for NPU input.
Run inside Docker on the NPU machine where maccel is installed.
"""

import os
import numpy as np
from PIL import Image

import maccel

# Paths (adjust if needed)
VAL_IMG_DIR = "imagenet_val20"
VAL_LABELS_TXT = "course_files_export/imagenet_val20.txt"
MXQ_MODEL_PATH = "compactnet.mxq"

# ---- Load validation labels ----
val_labels = {}
with open(VAL_LABELS_TXT, "r") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        fname = parts[0]
        label = int(parts[1])
        val_labels[fname] = label

print(f"Loaded {len(val_labels)} validation labels")

# ---- Preprocessing (must match calibration / step_2) ----
def preprocess(image_path: str) -> np.ndarray:
    img = Image.open(image_path).convert("RGB").resize((240, 240), Image.BILINEAR)
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = (img_array - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    # HWC -> CHW -> BCHW
    img_array = np.expand_dims(img_array.transpose(2, 0, 1), 0).astype(np.float32)
    return img_array


if not os.path.exists(MXQ_MODEL_PATH):
    raise FileNotFoundError(f"MXQ model not found at {MXQ_MODEL_PATH}")

# ---- NPU setup ----
npu_device = maccel.Accelerator(0)
npu_model = maccel.Model(MXQ_MODEL_PATH)
npu_model.launch(npu_device)

# Warmup
dummy = np.random.randn(1, 3, 240, 240).astype(np.float32)
for _ in range(3):
    npu_model.infer([dummy])

# ---- Run validation ----
correct = 0
total = 0

for fname, true_label in val_labels.items():
    img_path = os.path.join(VAL_IMG_DIR, fname)
    if not os.path.exists(img_path):
        print(f"Warning: missing image {img_path}, skipping")
        continue

    inp = preprocess(img_path)
    outputs = npu_model.infer([inp])

    logits = np.array(outputs[0])
    if logits.ndim == 2:
        pred = int(np.argmax(logits, axis=1)[0])
    else:
        pred = int(np.argmax(logits))

    if pred == true_label:
        correct += 1
    total += 1

accuracy = correct / total if total > 0 else 0.0
print(f"NPU Validation Accuracy: {accuracy:.4f} ({correct}/{total})")

npu_model.dispose()
