# 🧠 Driver Drowsiness Detection using Eye Closure and Yawning Analysis

A vision-based, non-intrusive driver fatigue detection system built with deep learning. The model classifies facial images into eye state (Open/Closed) and mouth state (Yawn/No Yawn), then fuses these predictions into a 3-level fatigue classification — Alert, Mild Fatigue, and Severe Fatigue — usable in real-time driver monitoring applications.

## 🎯 Problem Statement

Driver fatigue reduces alertness, reaction time, and decision-making ability, leading to a high risk of road accidents. Traditional drowsiness detection methods rely on vehicle behavior or wearable sensors, which are often intrusive and unreliable. This project builds a camera-based system that detects early signs of fatigue directly from facial indicators.

## 🔍 Approach

1. **Dataset**: 2,900 facial images across 4 balanced classes — `Closed`, `Open`, `no_yawn`, `yawn` (~725 images per class)
2. **Preprocessing**: Images resized to 224×224, normalized to [0,1], and augmented (rotation, zoom, brightness, horizontal flip) for the training set
3. **Modeling**: Two architectures trained and compared —
   - A custom CNN built from scratch (4 conv blocks + dense head)
   - MobileNetV2 with transfer learning (frozen ImageNet base → fine-tuned top 30 layers)
4. **Decision fusion**: The 4-class prediction is mapped into 3 fatigue stages:
   - `Open`, `no_yawn` → **Alert**
   - `yawn` → **Mild Fatigue**
   - `Closed` → **Severe Fatigue**
5. **Fatigue progression simulation**: Sequential frame predictions are grouped into time intervals to plot how fatigue evolves over a driving session, with automatic detection of stage transitions
6. **Live demo**: A Streamlit app with webcam capture for real-time fatigue-stage prediction

## 📊 Results

### Model Comparison (Test Set, n=439)

| Metric | Custom CNN | MobileNetV2 (Fine-tuned) |
|---|---|---|
| Accuracy | 83.60% | **93.62%** |
| Precision (macro) | 83.99% | **94.04%** |
| Recall (macro) | 83.55% | **93.63%** |

### Per-Class F1 Score

| Class | Custom CNN | MobileNetV2 |
|---|---|---|
| Closed | 96.5% | **98.2%** |
| Open | 96.3% | **98.2%** |
| no_yawn | 73.3% | **88.2%** |
| yawn | 67.7% | **89.7%** |

MobileNetV2 was selected as the final model — it outperformed the custom CNN on every class, most notably on the harder yawn/no_yawn distinction.

### 3-Level Fatigue Classification

- **Fatigue-stage accuracy: 93.62%**
- Critically, **Severe Fatigue was almost never confused with Alert** (only 1 misclassification out of 110), which matters most for a safety-critical system — the model reliably catches genuinely drowsy states.

## 🛠️ Tech Stack

- Python, TensorFlow / Keras
- CNN, Transfer Learning (MobileNetV2)
- OpenCV, PIL for image handling
- Streamlit + ngrok for live webcam demo
- scikit-learn for evaluation metrics

## 📂 Project Structure

```
├── Driver_Drowsiness_Detection.ipynb   # Full training & evaluation notebook
├── app.py                              # Streamlit webcam demo app
├── README.md
```

## 🚀 Running the Project

### Training Notebook
Open `Driver_Drowsiness_Detection.ipynb` in Google Colab, mount your Google Drive, and run cells top to bottom. The notebook downloads the dataset, splits it into train/val/test, trains both models, evaluates them, and runs the fatigue-fusion + progression-curve analysis.

### Live Webcam Demo (Streamlit)
```bash
pip install streamlit tensorflow pillow numpy
streamlit run app.py
```
Update `MODEL_PATH` in `app.py` to point to your saved `.keras` model file, then open the local URL Streamlit prints. Click **Capture your face** to get a real-time fatigue prediction.

## 📌 Limitations & Future Work

- `no_yawn` vs `yawn` remains the hardest distinction — both classes involve more visual variation (head angle, hand covering mouth) than the eye-state classes
- Current fusion logic treats yawning as automatically "Mild Fatigue" regardless of eye state; combining both signals per-frame would be more robust
- For production deployment, the system should require several consecutive "Severe Fatigue" frames before triggering an alert, to avoid false positives from a single blink
- Trained on a single public dataset — testing on more diverse lighting, camera angles, and demographics would improve generalization

## 📦 Dataset

Public dataset of driver facial images with 4 labeled classes (`Closed`, `Open`, `no_yawn`, `yawn`), organized for eye and mouth state classification.
