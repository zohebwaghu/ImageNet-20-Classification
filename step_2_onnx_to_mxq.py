"""
Step 2: Convert compactnet.onnx to compactnet.mxq for NPU deployment.
Uses calibration_images (240x240) and ImageNet normalization.
Run inside Docker on the NPU environment where qubee is installed.
"""

import os
import shutil

import numpy as np
from PIL import Image
from qubee import mxq_compile
from qubee.calibration import make_calib_man

# Preprocess function for calibration (must match training/inference normalization)
def preprocess_imagenet(image_path: str) -> np.ndarray:
    img = Image.open(image_path).convert("RGB").resize((240, 240), Image.BILINEAR)
    img_array = np.array(img, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_array = (img_array - mean) / std
    return img_array.astype(np.float32)  # HWC, qubee handles layout


CALIB_IMAGES_DIR = "calibration_images"
CALIB_DATA_DIR = "calibration_data"
ONNX_MODEL_PATH = "compactnet.onnx"
MXQ_OUTPUT_PATH = "compactnet.mxq"

if not os.path.exists(ONNX_MODEL_PATH):
    raise FileNotFoundError(f"ONNX model not found at {ONNX_MODEL_PATH}")

if not os.path.isdir(CALIB_IMAGES_DIR):
    raise FileNotFoundError(f"Calibration images directory not found at {CALIB_IMAGES_DIR}")

# Clean old calibration data
if os.path.exists(CALIB_DATA_DIR):
    shutil.rmtree(CALIB_DATA_DIR)

num_calib = len(os.listdir(CALIB_IMAGES_DIR))
print(f"Using {num_calib} calibration images from {CALIB_IMAGES_DIR}")

# Build calibration data
make_calib_man(
    pre_ftn=preprocess_imagenet,
    data_dir=CALIB_IMAGES_DIR,
    save_dir=".",
    save_name=CALIB_DATA_DIR,
    max_size=num_calib,
)

# Compile ONNX → MXQ
mxq_compile(
    model=ONNX_MODEL_PATH,
    calib_data_path=CALIB_DATA_DIR,
    quantize_method="maxpercentile",
    is_quant_ch=True,
    quantize_percentile=0.999,
    topk_ratio=0.01,
    quant_output="layer",
    save_path=MXQ_OUTPUT_PATH,
    backend="onnx",
)

print(f"Compiled MXQ model saved to {MXQ_OUTPUT_PATH}, size = {os.path.getsize(MXQ_OUTPUT_PATH) / (1024*1024):.2f} MB")
