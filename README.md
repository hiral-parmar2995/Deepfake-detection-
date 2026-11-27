# 🛡️ Deepfake Shield: Multi-Model AI Detector

A deepfake detection **research prototype** supporting three deep learning architectures:
1. **ResNet-50** (Deep Residual Learning)
2. **EfficientNet-B0** (Compound Scaled Convolutional Network)
3. **Xception-style Net** (compact custom depthwise-separable CNN trained from scratch; not the original pretrained Xception)

The pipeline works for both **still images** and **videos**, accompanied by **Grad-CAM visual explainability heatmaps**, an interactive **Streamlit dashboard**, and **comparative evaluation benchmarking**.

---

## 📌 Architecture Comparison

| Model | Key Concept | Primary Advantage for Deepfake Detection |
| :--- | :--- | :--- |
| **ResNet-50** | 50-layer Bottleneck Residual Blocks | Captures rich hierarchical facial representations without vanishing gradients. |
| **EfficientNet-B0** | Compound Scaling (Depth, Width, Resolution) | Extremely high parameter efficiency, fast inference, and low memory footprint. |
| **Xception-style** | Depthwise Separable Convolutions | Small custom network (no pretraining). For the real FaceForensics++ baseline use `timm.create_model("legacy_xception", pretrained=True)`. |

---

## 🗂️ Project Structure

```
deepfake_detector/
├── app.py                          # Streamlit UI with multi-model switcher
├── requirements.txt                # Python dependencies
├── README.md                       # Comprehensive documentation
├── models/
│   ├── deepfake_resnet50.pt        # Trained ResNet-50 checkpoint
│   ├── deepfake_efficientnet.pt    # Trained EfficientNet checkpoint
│   ├── deepfake_xception.pt        # Trained Xception checkpoint
│   └── face_detection_yunet_2023mar.onnx # OpenCV YuNet DNN face detector
├── dataset/
│   ├── real/                       # Real face images (for training/validation)
│   └── fake/                       # Manipulated / Deepfake face images
├── test_images/                    # Sample test faces (real & fake)
├── test_videos/                    # Sample test videos (real & fake)
├── outputs/
│   ├── models_comparison_barchart.png # 3-Model comparative accuracy/F1 chart
│   ├── classification_report_*.txt # Per-model classification reports
│   ├── confusion_matrix_*.png      # Per-model confusion matrices
│   └── roc_curve_*.png             # Per-model ROC curves
└── src/
    ├── model.py                    # Unified factory (ResNet-50, EfficientNet, Xception)
    ├── face_detector.py            # YuNet / Cascade face detection & cropping
    ├── dataset.py                  # PyTorch Dataset, DataLoaders & augmentations
    ├── train.py                    # Unified training loop with multi-model benchmark
    ├── train_resnet.py             # Dedicated ResNet-50 trainer
    ├── train_efficientnet.py       # Dedicated EfficientNet trainer
    ├── train_xception.py           # Dedicated Xception trainer
    ├── evaluate.py                 # Multi-model evaluation & comparative plotter
    ├── predict.py                  # CLI inference supporting all 3 models
    ├── video_utils.py              # Video frame sampling & aggregation
    └── gradcam_utils.py            # Dynamic multi-model Grad-CAM explainability
```

---

## 🚀 How to Run

### 1. Launch the Interactive Dashboard (Streamlit)
```bash
streamlit run app.py
```
> Select **ResNet-50**, **EfficientNet-B0**, or **Xception Net** from the sidebar dropdown. Upload images/videos or test with built-in samples to see real-time predictions and Grad-CAM heatmaps.

---

### 2. Train Any or All Models

**Train All Three Models with a Comparative Benchmark Table:**
```bash
python src/train.py --model all --group_split   # --group_split for datasets made of video frames
```

**Train Individual Models:**
```bash
# ResNet-50
python src/train.py --model resnet50
# or: python src/train_resnet.py

# EfficientNet-B0
python src/train.py --model efficientnet
# or: python src/train_efficientnet.py

# Xception
python src/train.py --model xception
# or: python src/train_xception.py
```

---

### 3. Multi-Model Evaluation & Comparative Plotting

To evaluate all models on the test set and generate the comparison bar chart:
```bash
python src/evaluate.py --model all --group_split   # same flag as training
```
*Outputs generated in `outputs/`:*
- [`outputs/models_comparison_barchart.png`](outputs/models_comparison_barchart.png)
- Individual confusion matrices: `confusion_matrix_resnet50.png`, `confusion_matrix_efficientnet.png`, `confusion_matrix_xception.png`
- Individual ROC curves: `roc_curve_resnet50.png`, `roc_curve_efficientnet.png`, `roc_curve_xception.png`

---

### 4. CLI Inference

Run predictions using any of the three architectures:
```bash
# Predict with ResNet-50
python src/predict.py --input test_images/test_fake.jpg --model_name resnet50 --save_gradcam

# Predict with EfficientNet
python src/predict.py --input test_images/test_fake.jpg --model_name efficientnet

# Predict with Xception
python src/predict.py --input test_images/test_fake.jpg --model_name xception

# Video detection
python src/predict.py --input test_videos/sample_fake.mp4 --model_name resnet50
```

---

## Data layout and splitting

Put face images in `dataset/real/` and `dataset/fake/` (or run `src/preprocess_dataset.py` on raw images; images with no detected face are skipped unless you pass `--keep_fallback`).

If your images are **frames from videos**, name them `<video_id>_f<frame>.jpg` and train/evaluate with `--group_split`, so all frames of one video land in the same split. Without it, near-identical frames appear in both train and test and the accuracy is inflated.

## Limitations (please read)

- `scripts/prepare_samples.py` creates a **synthetic smoke-test set** (one face, "fakes" made by blurring and tinting). Any metric from it is meaningless; it only proves the pipeline runs.
- Reported scores need a real test set: hundreds of images per class at least. `evaluate.py` warns when the test set is smaller than 25 per class.
- Detectors generalise poorly across datasets and generation methods; test on data from a different source than you trained on.
- This is a screening aid, not forensic proof.
