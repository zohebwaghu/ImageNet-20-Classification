# ImageNet-20 Classification + NPU Deployment

**Course:** DATA 255-12, Spring 2026  
**Author:** Zoheb Waghu

## Overview

Custom CNN (`CompactNetZW`) trained from scratch on a 20-class ImageNet subset, exported to ONNX, quantized to MXQ via `qubee`, and deployed on an NPU via `maccel`.

## Architecture — CompactNetZW

| Stage | Operation | Output Size | Channels |
|-------|-----------|-------------|----------|
| Input | — | 240 x 240 | 3 |
| Stem | 7x7 Conv s2 + 3x3 Conv + MaxPool s2 | 60 x 60 | 48 |
| Block A | 2x 3x3 Conv (s2 then s1) | 30 x 30 | 96 |
| Block B | 3x 3x3 Conv (s2, s1, s1) | 15 x 15 | 192 |
| Block C | 2x 3x3 Conv (s2 then s1) | 8 x 8 | 384 |
| Head | AvgPool(8) + Dropout(0.3) + FC | 1 x 1 | 20 |

**Parameters:** ~2.8M  
**NPU-safe ops only:** Conv2d, BatchNorm2d, ReLU, MaxPool2d, AvgPool2d, Linear

## Training Strategy

- **Optimizer:** AdamW (lr=2e-3, weight_decay=5e-4)
- **Schedule:** 3-epoch linear warmup + cosine decay over 50 epochs
- **Loss:** CrossEntropyLoss with label smoothing (0.1)
- **Mixup:** alpha=0.4
- **Augmentation:** RandomCrop, HorizontalFlip, Rotation, ColorJitter, RandomGrayscale, RandomErasing
- **Gradient clipping:** max_norm=5.0

## Repository Structure

```
├── lab1_training.ipynb       # Training notebook (model + training + ONNX export)
├── step_2_onnx_to_mxq.py    # ONNX → MXQ conversion (run in NPU Docker)
├── step_3_inference.py       # NPU inference + accuracy report (run in NPU Docker)
├── requirements.txt          # Python dependencies
├── course_files_export/      # Dataset & reference scripts (not tracked)
│   ├── imagenet_train20a/    # Training images (6,000)
│   ├── imagenet_val20/       # Validation images (1,000)
│   ├── imagenet_train20.txt  # Training labels
│   └── imagenet_val20.txt    # Validation labels
└── README.md
```

## Pipeline

1. **Train** — Run `lab1_training.ipynb` (GPU recommended: Colab H100 or local CUDA)
2. **Export** — ONNX export is the last cell of the notebook → `compactnet.onnx`
3. **Quantize** — `python step_2_onnx_to_mxq.py` inside NPU Docker → `compactnet.mxq`
4. **Infer** — `python step_3_inference.py` inside NPU Docker → prints accuracy

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

For NPU steps (2 & 3), run inside the lab's Docker container where `qubee` and `maccel` are available.

## Dataset

20-class subset of ImageNet (300 train / 50 val per class). Label files use leading whitespace and variable spacing — handled by `.strip()` and `.split()`.
