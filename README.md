# Facial Attractiveness Prediction

Real-time facial attractiveness scoring using deep learning. Runs in the browser with webcam support.

**Live demo:** `web/index.html` (serve with any HTTP server)

## Quick Start

```bash
# Serve the web app
cd web && python3 -m http.server 8080
# Open http://localhost:8080
```

The web app uses your webcam, detects faces with MediaPipe, and scores them 0-10 using an EfficientNet-B0 model running in the browser via ONNX Runtime Web. Scores update at 10 FPS and display the top-25% average each second.

## Model

- **Architecture:** EfficientNet-B0 (5.3M params, 7.7MB quantized)
- **Training data:** SCUT-FBP5500 (5,500 faces) + MEBeauty (2,198 faces) + FairFace (97K model-labeled)
- **Test Pearson correlation:** 0.8779
- **Output range:** 0-10 (stretched from model's raw range)

## Project Structure

```
facial-attractiveness/
  web/
    index.html           # Browser app (webcam + scoring)
    beauty_model.onnx    # ONNX model for browser inference
  train.py               # Local training script (MPS/CUDA/CPU)
  modal_train.py          # Cloud training on Modal A100
  augmentation.py         # Augmentation pipeline (lighting, shadows, vignette)
  live_demo.py            # Python webcam demo (alternative to web app)
  extract_mesh.py         # 3D face mesh extraction demo
  modal_generate_angles.py  # Face angle augmentation via diffusion
  modal_label_fairface.py   # Label FairFace dataset with trained model
  beauty_v7b_best.pth     # Production model weights (EfficientNet-B0)
  models/                 # Previous model checkpoints
  dataset/                # Training data (not in repo)
```

## Training

### Local (M3 Pro / MPS)

```bash
python -m venv venv && source venv/bin/activate
pip install torch torchvision mediapipe opencv-python scikit-learn pillow

# Download datasets into dataset/ directory:
#   - SCUT-FBP5500: dataset/Images/Images/*.jpg + dataset/labels.txt
#   - MEBeauty: dataset/MEBeauty/

python train.py                  # Fine-tune from existing weights
python train.py --from-scratch   # Train from ImageNet
```

### Cloud (Modal A100)

```bash
pip install modal
modal run modal_train.py
```

### Export to ONNX for web

```bash
python -c "
import torch, torch.nn as nn
from torchvision import models

model = models.efficientnet_b0(weights=None)
model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, 1))
model.load_state_dict(torch.load('beauty_v7b_best.pth', map_location='cpu'))
model.eval()
torch.onnx.export(model, torch.randn(1,3,224,224), 'web/beauty_model.onnx',
    input_names=['input'], output_names=['score'], opset_version=13, dynamo=False)
"
```

## Datasets

| Dataset | Images | Ethnicities | Scale | Source |
|---------|--------|-------------|-------|--------|
| SCUT-FBP5500 | 5,500 | Asian (73%), Caucasian (27%) | 1-5, 60 raters | [GitHub](https://github.com/HCIILAB/SCUT-FBP5500-Database-Release) |
| MEBeauty | 2,198 | 6 ethnic groups | 1-10, 300 raters | [GitHub](https://github.com/fbplab/MEBeauty-database) |
| FairFace | 97,698 | 7 races, balanced | Model-labeled | [GitHub](https://github.com/joojs/fairface) |

## Model Version History

All previous checkpoints are in `models/`. The production model is `beauty_v7b_best.pth`.

| Version | Arch | Training Data | Loss | Test Pearson | Notes |
|---------|------|---------------|------|-------------|-------|
| v5 | EfficientNet-B0 | 7K, 0-10 stretched | Weighted MSE | 0.84 | First good model, direct 0-10 output |
| v6 | EfficientNet-B0 | 7K, 0-10 stretched | MSE + oversampling | 0.84 | Removed weighted loss, better low-end spread |
| v7 | EfficientNet-B0 | 105K (7K + FairFace) | Weighted MSE | 0.87 | Added 97K model-labeled FairFace images |
| **v7b** | **EfficientNet-B0** | **105K** | **MSE** | **0.88** | **Production model. Best Pearson overall** |
| v8 | EfficientNet-B0 | 7K | MSE + augmentation | 0.86 | Added shadow/vignette/lighting augmentation |
| v9 | ResNet-18 | 7K | MSE + augmentation | 0.85 | Switched architecture, wider range |
| v10 | ResNet-18 | 7K, bell-curve labels | MSE | 0.81 | Rank-based labels, too conservative |
| v11 | ResNet-18 dual-head | 7K | Gaussian NLL | 0.85 | Uncertainty estimation, experimental |

## Known Limitations

- **Webcam quality:** Model was trained on portrait-quality photos. Webcam frames with harsh lighting, wide-angle distortion, or odd angles score lower.
- **Ethnicity bias:** Training data is 73% Asian faces rated by Chinese university students. Less calibrated for other demographics.
- **Score compression:** Model clusters predictions toward the middle. Post-hoc linear stretch maps the actual output range to 0-10.
- **No angle robustness:** Frontal faces score higher than angled faces since training data is mostly frontal.

## Improving the Model

Key levers for better performance:
1. **More diverse training data** — request access to [10k US Faces](http://www.wilmabainbridge.com/facememorability2.html) or [Chicago Face Database](https://www.chicagofaces.org/)
2. **Label Distribution Learning** — predict rating distributions instead of means (0.95 Pearson in literature)
3. **Angle augmentation** — generate multi-angle face views for training
4. **CelebA pretrain** — pretrain backbone on 200K celebrity faces before fine-tuning
