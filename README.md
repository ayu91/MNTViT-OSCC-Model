# MNTViT-OSCC

**MNTViT-OSCC** is a lightweight, hybrid **CNN–Vision Transformer** architecture designed for **Oral Squamous Cell Carcinoma (OSCC)** classification. It combines local spatial feature extraction from a pretrained `MobileNetV3-Small` backbone with global contextual modeling from a custom `ViT-Tiny` branch, fused via a **Bidirectional Cross-Attention Fusion (BCAF)** module and refined with a **Squeeze-and-Excitation (SE)** block.

---

## Architecture Overview

The model processes `224 × 224 × 3` input images through two parallel branches before fusing and classifying them:

1. **CNN Branch (`CNNBranch`)**
   - Uses a pretrained `MobileNetV3-Small` (`IMAGENET1K_V1`) feature extractor (classifier head excluded).
   - Produces a `B × 576 × 7 × 7` feature map, flattened to `49` spatial tokens.
   - Projects tokens linearly from `576` to `D` (`embed_dim=128`), outputting **`B × 49 × 128`**.

2. **Vision Transformer Branch (`ViTBranch`)**
   - Custom lightweight ViT trained from scratch (not DeiT-Ti).
   - **Patch Embedding:** `Conv2d` with `patch_size=16`, yielding `196` patch tokens + `1` learnable `[CLS]` token (`197` tokens total).
   - **Configuration:** `embed_dim=128`, `num_heads=4`, `depth=4`, `mlp_ratio=4.0`, `dropout=0.1`.
   - Outputs **`B × 197 × 128`** with the `[CLS]` token at index `0`.

3. **Bidirectional Cross-Attention Fusion (`BCAFModule`)**
   - Enables two-way interaction between local CNN tokens and global ViT tokens:
     - **CNN → ViT (`cnn2vit`):** CNN tokens query the ViT token sequence, followed by a residual feed-forward network (FFN) and mean pooling (`B × D`).
     - **CLS → CNN (`cls2cnn`):** The ViT `[CLS]` token queries the CNN spatial tokens, followed by a residual FFN (`B × D`).
   - Concatenates both streams into a **`B × 2D`** (`B × 256`) representation.
   - When a direction is disabled (e.g., in ablation modes), it falls back to raw mean-pooled CNN tokens or the raw `[CLS]` token.

4. **Channel Recalibration (`SEBlock`)**
   - Optional Squeeze-and-Excitation block (`channels=256`, `reduction=8`) that dynamically reweights the fused feature vector prior to classification.

5. **Classifier Head**
   - Two-layer MLP with ReLU activations and dropout:
     `Linear(256 → 128) → ReLU → Dropout(0.4) → Linear(128 → 64) → ReLU → Dropout(0.4) → Linear(64 → num_classes)`
   - New layers (`bcaf`, `se`, `classifier`, `single_proj`) are initialized with **Xavier uniform** initialization.

---

## Ablation & Fusion Modes

`MNTViT_OSCC` supports six built-in `fusion` modes for easy ablation studies:

| Mode | Description |
| :--- | :--- |
| `'bcaf'` *(default)* | Full bidirectional cross-attention (`cnn2vit` + `cls2cnn`). |
| `'cnn2vit'` | Unidirectional: CNN tokens query ViT tokens; raw `[CLS]` is used. |
| `'cls2cnn'` | Unidirectional: ViT `[CLS]` queries CNN tokens; raw mean CNN token is used. |
| `'concat'` | Direct concatenation of mean-pooled CNN tokens and ViT `[CLS]` token (no cross-attention). |
| `'cnn_only'` | CNN branch only, linearly projected to `2D`. |
| `'vit_only'` | ViT branch only (`[CLS]` token), linearly projected to `2D`. |

---

## Requirements

- Python 3.8+
- PyTorch (`torch`)
- TorchVision (`torchvision`)

```bash
pip install torch torchvision
