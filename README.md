# 🌊 Underwater Image Enhancement Using Laplace Decomposition with YOLOv2

> **Published Research** | Amrita School of Engineering, Amrita Vishwa Vidyapeetham, Bengaluru

[![MATLAB](https://img.shields.io/badge/MATLAB-R2022a+-orange?logo=mathworks)](https://www.mathworks.com/)
[![Accuracy](https://img.shields.io/badge/CNN%20Accuracy-96.46%25-brightgreen)]()
[![mAP](https://img.shields.io/badge/YOLOv2%20mAP-0.866-blue)]()
[![PSNR](https://img.shields.io/badge/PSNR-32.27%20dB-yellow)]()

---

## 📌 About

This project presents a **novel multi-stage underwater image enhancement framework** that integrates:
- Frequency domain analysis (FFT Low-Pass Filter)
- Dark Channel Prior (DCP) Dehazing
- White Patch Retinex Color Correction
- Discrete Wavelet Transform (DWT) Decomposition
- Laplacian Edge Enhancement & High-Frequency Amplification
- Non-Local Means Denoising

Enhanced images are processed using **YOLOv2 for object detection** and a **custom 10-layer CNN for classification** across 13 underwater object categories.

---

## 🏗️ Pipeline Architecture

```
Input Image
    │
    ├──► Low Pass Filter (FFT, D₀=30)
    │         │
    │         ▼
    │    Dehazing (Dark Channel Prior, ω=0.9)
    │         │
    │         ▼
    │    White Balancing (White Patch Retinex, P=70%)
    │
    ├──► DWT Decomposition (db1 wavelet)
    │         │
    │         ▼
    │    High Frequency Amplification (β=2)
    │
    └──► Image Fusion → Contrast Adjustment → Non-Local Means Denoising
                                │
                    ┌───────────┴───────────┐
                    ▼                       ▼
             YOLOv2 Detection         CNN Classification
             (mAP: 0.866)             (Accuracy: 96.46%)
```

---

## 📊 Results

### Image Quality Metrics
| Metric | Raw Images | Enhanced Images |
|--------|-----------|-----------------|
| PSNR (dB) | 24.15 | **32.27** |
| Entropy | 6.03 | **7.20** |
| Standard Deviation | 0.28 | **0.35** |
| NIQE (lower is better) | 5.24 | **3.92** |

### Object Detection (YOLOv2)
| Metric | Raw Images | Enhanced Images |
|--------|-----------|-----------------|
| mAP@0.5 | 0.623 | **0.866** |
| Precision | 0.687 | **0.892** |
| Recall | 0.654 | **0.879** |
| Average IoU | 0.591 | **0.812** |

### Classification (CNN)
| Metric | Raw Images | Enhanced Images |
|--------|-----------|-----------------|
| Accuracy (%) | 72.3 | **96.46** |
| Average Confidence | 0.681 | **0.923** |
| Absolute Improvement | — | **+24.2%** |

---

## 🗂️ Project Structure

```
├── main.m                          # Main pipeline script
├── Cnn_label.m                     # CNN classification script
├── imageMetrics.m                  # Quality metrics (PSNR, Entropy, NIQE, Std Dev)
├── resize_my_images.m              # Batch image preprocessing utility
├── net.mat                         # Trained CNN model
├── detector.mat                    # Trained YOLOv2 detector
├── Yolov2_lgraph.mat               # YOLOv2 network architecture
├── gTruth.mat                      # Ground truth annotations
├── groundTruthLabelingSession.mat  # MATLAB Image Labeler session
├── traininfo.mat                   # CNN training info/logs
├── info.mat                        # YOLOv2 training info/logs
└── research_paper.pdf              # Published research paper
```

---

## 🛠️ Requirements

- **MATLAB R2022a** or later
- **Toolboxes Required:**
  - Image Processing Toolbox
  - Deep Learning Toolbox
  - Computer Vision Toolbox
  - Wavelet Toolbox

---

## 🚀 How to Run

### Step 1 — Clone the Repository
```bash
git clone https://github.com/lankamokshagna-cyber/underwater-image-enhancement-using-yolov2.git
cd underwater-image-enhancement-using-yolov2
```

### Step 2 — Open MATLAB and Set Path
```matlab
addpath(genpath(pwd));
```

### Step 3 — Run the Main Pipeline
```matlab
run('main.m')
```
- A file dialog will open — **select any underwater image** (`.jpg` / `.png`)
- The pipeline will process it through all stages and display results
- Metrics (PSNR, Entropy, NIQE, Std Dev) will be printed in the console

### Step 4 — Run CNN Classification Only
```matlab
run('Cnn_label.m')
```

### Step 5 — Batch Preprocess Images
Edit the paths in `resize_my_images.m` then:
```matlab
run('resize_my_images.m')
```

---

## 🐟 Object Categories (13 Classes)

| Class 1–5 | Class 6–10 | Class 11–13 |
|-----------|-----------|------------|
| Aqua Fish | Human | Stachu |
| Boat | Ornament | Stone |
| Fish | Paper | Toy |
| Fishes | Sea Animal | |
| Hand | Shark | |

---

## 📐 Key Parameters

| Parameter | Value | Purpose |
|-----------|-------|---------|
| D₀ | 30 pixels | Fourier cutoff frequency |
| ω | 0.9 | Haze retention (DCP) |
| P | 70th percentile | White Patch Retinex |
| α | 0.2 | Laplacian edge strength |
| β | 2 | High-frequency amplification |
| σ | 0.5 | Gaussian blur std deviation |
| t₀ | 0.1 | Min transmission bound |
| γ | 2.2 | Gamma correction |

---

## 📄 Research Paper

This work is published. See `research_paper.pdf` for the full paper:

> **"Advanced Enhancement Techniques for Underwater Imaging: Combining Laplace Decomposition with YOLOv2 for Enhanced Clarity and Object Detection"**
> Lanka Mokshagna Sri Sai, Gayathri R
> Department of Electronics and Communication Engineering,
> Amrita School of Engineering, Amrita Vishwa Vidyapeetham, Bengaluru, India

---

## 👤 Author

**Lanka Mokshagna Sri Sai**
- 📧 bl.en.u4ece23223@bl.students.amrita.edu
- 🎓 B.Tech ECE, Amrita School of Engineering, Bengaluru
- 🐙 GitHub: [@lankamokshagna-cyber](https://github.com/lankamokshagna-cyber)

---

## ⭐ Star this repo if you found it helpful!
