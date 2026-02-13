**# Robust Cross-Domain DeepFake Detection via Dual-Stream Swin-Wavelet Transformer

[![Python](https://img.shields.io/badge/Python-3.9-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.13.1-EE4C2C.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Amrita](https://img.shields.io/badge/Institution-Amrita_Vishwa_Vidyapeetham-red)](https://www.amrita.edu/)

> **State-of-the-Art DeepFake Detection:** A novel dual-stream architecture combining **Swin Transformer V2** (Spatial) and **Discrete Wavelet Transform** (Frequency) to detect hyper-realistic DeepFakes with superior cross-domain generalization.

---

## 📌 Overview

Generative AI and face-swapping technologies have evolved to produce hyper-realistic synthetic content, challenging traditional detection methods. Current detectors often suffer from:
1.  **Domain Gap:** Failure to generalize from one manipulation type to another.
2.  **Texture Bias:** Misclassifying compressed real videos (e.g., from social media) as fake due to artifacts.

**Our Solution:**
We propose a **Dual-Stream Swin-Wavelet Transformer** that analyzes both:
* **Spatial Stream:** Uses *Swin Transformer V2* to capture global semantic inconsistencies and visual artifacts.
* **Frequency Stream:** Uses *Discrete Wavelet Transform (DWT)* to decompose images into sub-bands (LL, LH, HL, HH), isolating invisible up-sampling artifacts.

---

## 🏗️ Architecture

![Architecture Diagram](assets/architecture_diagram.png)
*(Note: Upload your architecture diagram to an `assets` folder in your repo)*

Our framework consists of two parallel streams fused via a concatenation layer and an MLP classifier. We employ a **Three-Stage Training Strategy**:
1.  **GenImage Pre-training:** Learning diffusion artifacts from 1.3M AI-generated images.
2.  **Celeb-DF Transfer Learning:** Adapting to face-swap video domains.
3.  **Robustness Training:** Explicit training on compressed/degraded data (Gaussian blur, JPEG, H.264) to reduce false positives.

---

## 🚀 Key Results

Our model achieves **State-of-the-Art (SOTA)** performance on the challenging **Celeb-DF v2** dataset, significantly outperforming existing methods.

| Model | Dataset | Accuracy | AUC Score |
| :--- | :--- | :--- | :--- |
| **Ours (Swin-Wavelet)** | **Celeb-DF v2** | **98.35%** | **99.89%** |
| Swin-Fake | Celeb-DF v2 | - | 88.80% |
| MH-FFNet | Celeb-DF v2 | - | 83.44% |
| MSWT | Celeb-DF v2 | - | 80.65% |
| CrossDF | Celeb-DF v2 | - | 77.90% |

**Robustness:**
* Reduced False Positives on compressed real videos from **18.3% → 2.2%**.
* Strong cross-dataset generalization on **FaceForensics++ (96.2%)** and **DFDC (89.7%)**.

---

## 📂 Datasets

We utilize two primary datasets for training and evaluation. Please request access from their respective creators:

* **[Celeb-DF v2](https://github.com/yuezunli/celeb-deepfakeforensics):** Large-scale challenging DeepFake video dataset.
* **[GenImage](https://github.com/GenImage-Dataset/GenImage):** Million-scale benchmark for AI-generated image detection.

---

## 🛠️ Installation

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/YOUR_USERNAME/DeepFake-Swin-Wavelet.git](https://github.com/YOUR_USERNAME/DeepFake-Swin-Wavelet.git)
    cd DeepFake-Swin-Wavelet
    ```

2.  **Create a virtual environment (Recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

---

## 🏃 Usage

### 1. Training
To train the model from scratch using our 3-stage pipeline:
```bash
python train.py --batch_size 32 --epochs 20 --lr 1e-4**
