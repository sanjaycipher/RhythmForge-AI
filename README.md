# RhythmForge-AI

**Clinical-Grade ECG Digitization, Signal Quality Indexing & Dual-ONNX Arrhythmia Classification Platform**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-U--Net%20%26%20SE--ResNet--1D-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU%20%3C15ms-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Signal%20Digitization-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![NeuroKit2](https://img.shields.io/badge/NeuroKit2-DWT%20Delineation-2E7D32)](https://neuropsychology.github.io/NeuroKit/)
[![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Material UI](https://img.shields.io/badge/Material%20UI-9.x-007FFF?logo=mui&logoColor=white)](https://mui.com/)

**RhythmForge-AI** is a full-stack neuro-symbolic cardiac electrophysiology platform that converts paper/scanned ECG strips (PNG, JPG, PDF) and raw CSV time-series into calibrated `500 Hz` waveforms, performs beat-by-beat wave delineation, and classifies 13 cardiac arrhythmias using a **PhysioNet-trained `SE-ResNet-1D` ONNX model** gated by **ACC/AHA deterministic physiological guardrails**.

> **Clinical Decision Support Disclaimer:** RhythmForge-AI is built for clinical decision-support, research, and educational evaluation only. All arrhythmia classifications, interval measurements, and beat annotations must be reviewed by a qualified physician or cardiologist prior to clinical action.

---

## Key Engineering Highlights & Benchmarks

- **End-to-End Paper-to-Waveform Digitization (`digitizer.py`):**
  - Custom **PyTorch U-Net** semantic segmentation (`weights/model.pth`) + **OpenCV** (`3.0x` Lanczos-4 upscaling, continuity-locked column tracing, watermark rejection, and multi-lead row isolation) converts scanned paper ECGs into calibrated `5,000`-sample (`10 s @ 500 Hz`) 1D waveforms.
- **Low-Latency `SE-ResNet-1D` ONNX Inference (`models_cnn1d.py`):**
  - Squeeze-and-Excitation 1D Residual Network trained directly on `mitdb`, `afdb`, and `svdb` PhysioNet strips (`97.44%` validation accuracy, `0.9742` Macro F1 across 13 classes) exported to `weights/se_resnet1d_ecg.onnx` (`10.89 ms` single-strip CPU inference via `onnxruntime`), with an XGBoost (`weights/arrhythmia_xgb.json`) 38-feature fallback.
- **Deterministic ACC/AHA Physiological Guardrails (`main.py`):**
  - **Slope-Weighted QRS Energy Detection & 30% Derivative Width Calibration:** Separates sharp QRS complexes from broad T-waves and prevents ST/P–R shoulder inflation (`74–98 ms` on narrow sinus strips; `>= 124 ms` on wide VTach).
  - **Independent P–P vs. R–R AV Dissociation & Sanity Bounds:** Filters physiologically impossible ML candidates (e.g., blocking `TdP` below `145 bpm` or narrow QRS, `VTach` on narrow/1:1 sinus beats, `VFib` on organized bradycardia, and `AFib` when regular 1:1 sinus P-waves are intact).
- **Signal Quality Index (SQI) & Multi-Strip Batch Inspector (`visualizer.py`, `ecg-frontend/`):**
  - Renders clinical annotated strip previews (P-waves, R-peaks, beat labels, HR/QRS/PR/CV_RR metrics, and Top-3 differential diagnoses) in a 1-row, 2-column Material UI batch grid with full-screen zoom and PNG export.

---

## System Architecture

```text
Paper ECG Image / PDF / CSV
   │
   ▼
┌───────────────────────────────────────────┐
│  PyTorch U-Net + OpenCV Digitizer         │  ──► 3.0x Lanczos-4, SQI lead isolation, 500 Hz 1D signal
└───────────────────────────────────────────┘
   │
   ▼
┌───────────────────────────────────────────┐
│  NeuroKit2 DWT + Slope-Weighted DSP       │  ──► R-peaks, 30% slope QRS ms, PR ms, CV_RR, Vereckei vi/vt
└───────────────────────────────────────────┘
   │
   ▼
┌───────────────────────────────────────────┐
│  SE-ResNet-1D ONNX + ACC/AHA Guardrails   │  ──► Top-3 Differential Consensus + Physiological Sanity Gate
└───────────────────────────────────────────┘
   │
   ▼
┌───────────────────────────────────────────┐
│  FastAPI REST API & Matplotlib Visualizer │  ──► /api/analyze-image, /api/analyze-batch, /api/analyze-ecg
└───────────────────────────────────────────┘
   │
   ▼
┌───────────────────────────────────────────┐
│  React 19 + Material UI Batch Workspace   │  ──► 2-Column Diagnostic Cards, Zoom Modal & PNG Download
└───────────────────────────────────────────┘
```

---

## Repository Structure

```text
RhythmForge-AI/
├── ecg-backend/
│   ├── main.py                  # FastAPI server, DSP pipeline, ONNX + ACC/AHA guardrails
│   ├── digitizer.py             # PyTorch U-Net + OpenCV paper-to-500Hz waveform extractor
│   ├── visualizer.py            # Annotated clinical ECG strip PNG generator
│   ├── models_cnn1d.py          # SE-ResNet-1D PyTorch architecture & z-score normalizer
│   ├── train_cnn1d.py           # PhysioNet (mitdb/afdb/svdb) 1D-CNN trainer & ONNX exporter
│   ├── ml_features.py           # 38-feature electrophysiology & wavelet vector extractor
│   ├── train_classifier.py      # Multi-database PhysioNet XGBoost trainer
│   ├── requirements.txt         # Python dependencies
│   └── weights/
│       ├── model.pth            # Pretrained U-Net trace segmentation weights
│       ├── se_resnet1d_ecg.onnx # SE-ResNet-1D ONNX classifier (13 arrhythmia classes)
│       └── se_resnet1d_meta.json# Class names & validation metrics metadata
├── ecg-frontend/
│   ├── src/
│   │   ├── App.jsx              # Multi-strip drag-and-drop & 2-column MUI results grid
│   │   └── api/client.js        # Axios client for single, batch, and CSV endpoints
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
├── .gitignore
└── README.md
```

---

## Local Setup & API Usage

### 1. Backend Setup (FastAPI + ONNX Runtime)

```bash
cd ecg-backend
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000
```

### 2. Frontend Setup (React 19 + Vite + MUI)

```bash
cd ecg-frontend
npm install
npm run dev -- --host 127.0.0.1
```

Open `http://127.0.0.1:5173` in your browser.

### 3. API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/analyze-image` | Digitize & classify a single PNG/JPG/PDF ECG strip |
| `POST` | `/api/analyze-batch` | Batch-analyze multiple ECG strips concurrently |
| `POST` | `/api/analyze-ecg` | Analyze a raw 1D ECG CSV waveform |
| `GET` | `/api/generate-rhythm` | Generate and classify a synthetic 500 Hz rhythm strip |

**Sample `POST /api/analyze-image` Request:**

```bash
curl -X POST "http://127.0.0.1:8000/api/analyze-image" \
  -F "file=@sample_vtach.png"
```

**Sample Response Excerpt:**

```json
{
  "status": "success",
  "primary_diagnosis": "Ventricular Tachycardia (VTach)",
  "confidence_percent": 99.4,
  "severity": "critical",
  "classification_engine": "SE-ResNet-1D ONNX + ACC/AHA Guardrails",
  "metrics": {
    "heart_rate_bpm": 111.5,
    "qrs_duration_ms": 124.7,
    "pr_interval_ms": 160.0,
    "cv_rr": 0.394
  },
  "differential_diagnoses": [
    { "diagnosis": "Ventricular Tachycardia (VTach)", "probability": 99.4 }
  ]
}
```

---

## Author

**Sanjay Kumar R** — Clinical Cardiac Analyst & Applied AI / Full-Stack Engineer  
GitHub: [@sanjaycipher](https://github.com/sanjaycipher) | Portfolio: [sanjaykumarmk14.vercel.app](https://sanjaykumarmk14.vercel.app/)
