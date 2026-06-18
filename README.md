# Kerbeus: Detecting and Preventing Modality Collapse in Multimodal Skin Lesion Classification

## Overview

Kerbeus is a multimodal deep learning framework for skin lesion classification that combines dermoscopic images, clinical images, and structured patient metadata.

The project focuses on a common challenge in multimodal learning known as **modality collapse**, where a model relies heavily on one modality (typically images) while ignoring other valuable information such as clinical metadata.

To address this problem, Kerbeus introduces a robust multimodal architecture that combines:

* Cross-Modal Attention Fusion
* Triple CLIP Alignment
* Two-Sided Gradient Balancing
* Reliability-Aware Gating
* FT-Transformer based Tabular Encoding

The model was evaluated on the Derm7pt dataset and demonstrated improved modality utilization, robustness, and classification performance.

---

## Problem Statement

Multimodal medical AI systems often receive information from multiple sources:

* Dermoscopic Images
* Clinical Images
* Patient Metadata

However, during training, deep neural networks frequently over-rely on image features and ignore metadata, resulting in:

* Reduced robustness
* Poor generalization
* Failure on clinically important edge cases

This phenomenon is known as **modality collapse**.

Kerbeus was designed to detect, measure, and mitigate this issue.

---

## Key Features

### Cross-Modal Attention

Allows image and tabular representations to interact before final classification.

### Triple CLIP Alignment

Aligns image, tabular, and fused representations within a shared embedding space.

### Gradient Balancing

Prevents dominant modalities from monopolizing optimization updates.

### Reliability Gate

Dynamically adjusts modality importance based on input quality and perturbations.

### FT-Transformer Encoder

Uses attention-based tabular representation learning instead of a simple MLP.

---

## Architecture

Input Modalities:

* Dermoscopy Image
* Clinical Image
* Patient Metadata

Pipeline:

1. Dual InceptionV3 image encoders
2. FT-Transformer tabular encoder
3. Cross-modal attention fusion
4. Triple CLIP alignment
5. Reliability-aware gating
6. Classification head

---

## Dataset

### Derm7pt Dataset

The dataset contains:

* Dermoscopic Images
* Clinical Images
* Structured Metadata

Target classes:

* Melanoma (MEL)
* Basal Cell Carcinoma (BCC)
* Nevus (NEV)
* Seborrheic Keratosis (SK)
* Miscellaneous Lesions (MISC)

---

## Results

| Model      | Macro F1 |
| ---------- | -------- |
| Baseline   | 0.4757   |
| Baseline++ | 0.6712   |
| Kerbeus    | 0.7311   |

### Modality Contribution

Baseline:

* Image: 82.98%
* Tabular: 17.03%

Kerbeus:

* Image: 61.41%
* Tabular: 38.59%

### Gradient Ratio

Baseline:

* 8.82

Kerbeus:

* 1.60

These results indicate significantly improved modality balance and reduced modality collapse.

---

## Tech Stack

### Deep Learning

* PyTorch
* TorchVision

### Data Processing

* NumPy
* Pandas
* Scikit-Learn

### Models

* InceptionV3
* FT-Transformer
* Multi-Head Attention
* CLIP-style Contrastive Learning

### Training Techniques

* Mixed Precision Training
* Weighted Random Sampling
* Curriculum Learning
* Gradient Balancing
* Reliability-Aware Fusion

---

## Repository Structure

```text
Kerbeus/
│
├── kerbeus_Group9.ipynb
├── README.md
├── requirements.txt
└── assets/
```

---

## Future Work

* Vision Transformer (ViT) based image encoders
* Larger multimodal dermatology datasets
* Advanced uncertainty estimation
* Cross-dataset evaluation
* Token-level multimodal fusion

---

## Authors

Developed as part of a course project at IIT Kanpur.
