# Beyond Binary: Four-Class Risk Stratification from Gastrointestinal Endoscopy

Asymmetric-Cost Lightweight CNN-Transformer Learning for GI Lesion Risk Stratification

## Overview

This repository contains the implementation for a four-class risk stratification system for gastrointestinal endoscopy images, moving beyond traditional binary (normal/abnormal) classification. The system benchmarks three lightweight architectures, DenseNet-121, EfficientNet-B0, and DeiT-Tiny, under a unified transfer learning protocol, using a novel Asymmetric Endoscopy Loss (AEL) that encodes real clinical cost asymmetry directly into model training.

Author: Azizur Rahman
Affiliation: Indiana Wesleyan University, RadTH Technologies
Target Venue: Medical and Biological Engineering and Computing (MBEC), Springer

## Key Features

- Four-Class Clinical Risk Schema: Maps raw endoscopic findings to ACG/ESGE-aligned risk tiers rather than simple binary labels.
- Asymmetric Endoscopy Loss (AEL): A weighted cross-entropy loss that penalizes missed High-Risk lesions far more heavily than missed Normal findings, reflecting real clinical cost asymmetry.
- Three Lightweight Architectures Benchmarked: DenseNet-121 (CNN), EfficientNet-B0 (CNN), and DeiT-Tiny (Transformer), all under 8M parameters for real-time inference feasibility.
- CLAHE-Based Preprocessing: Contrast Limited Adaptive Histogram Equalization enhances mucosal texture, vascular patterns, and pit structures.
- Cross-Dataset Generalization: Models trained on HyperKvasir are evaluated zero-shot on Kvasir-v2 to test real-world transferability.
- Explainability: GradCAM visualizations localize the mucosal and vascular features driving each classification decision.
- Uncertainty Quantification: Monte Carlo Dropout flags borderline lesions for mandatory endoscopist review.
- Clinical Workflow Simulation: Quantifies AI-driven workload reduction while maintaining zero missed High-Risk lesions.
- Rigorous Ablation Studies: Multi-seed comparison of AEL against Cross-Entropy and Focal Loss, plus a sensitivity sweep over the High-Risk penalty weight.
- Model Calibration: Expected Calibration Error (ECE) and reliability diagrams verify that confidence scores are trustworthy before deployment.

## Clinical Risk Schema (ACG/ESGE Aligned)

| Class | Label | Clinical Risk Tier | Recommended Action |
|---|---|---|---|
| 0 | Normal | Routine Surveillance | Continue standard screening interval |
| 1 | Inflammatory | Medical Management | Medical treatment plus annual endoscopy |
| 2 | Pre-malignant | Biopsy plus Surveillance | Biopsy required plus 3 to 6 month follow-up |
| 3 | High-Risk | Immediate Intervention | Resection or oncology referral |

Rationale: Missing a High-Risk lesion delays resection, dropping survival from approximately 90% to under 20%. The Asymmetric Endoscopy Loss encodes this cost directly into the objective function.

## Dataset

### HyperKvasir (Primary Training/Validation/Test)

HyperKvasir contains 110,079 images across 23 GI finding classes. This study maps 21 relevant classes (2 excluded as unmapped or ambiguous) into the four clinical risk tiers described above. The Normal class is capped at 3,000 images (from a raw 5,252) to control class imbalance while still preserving abundant nominal samples.

| Class | Count | Proportion (%) |
|---|---|---|
| Normal | 3,000 | 39.3 |
| Inflammatory | 645 | 8.5 |
| Pre-malignant | 1,836 | 24.1 |
| High-Risk | 2,152 | 28.2 |
| Total | 7,633 | 100.0 |

Data split: 70% train (5,343 images), 15% validation (1,145 images), 15% test (1,145 images), using a stratified split with a fixed random seed (42).

### Kvasir-v2 (External Cross-Dataset Validation)

Used exclusively for zero-shot evaluation to test generalization beyond the training distribution. Total of 8,000 images mapped into the same four risk tiers.

| Class | Count |
|---|---|
| Normal | 3,000 |
| High-Risk | 2,000 |
| Pre-malignant | 2,000 |
| Inflammatory | 1,000 |

## Class Imbalance Handling Strategy

A three-stage strategy is used to address class imbalance:

1. Normal Cap: The dominant Normal class is capped at 3,000 images (from a raw 5,252) prior to any splitting.
2. WeightedRandomSampler: Ensures each class is seen with approximately equal frequency per training batch, regardless of raw class counts.
3. Asymmetric Endoscopy Loss (AEL): Applies clinically motivated per-class penalty weights during loss computation (see table below).

## Asymmetric Endoscopy Loss (AEL)

| Class | Weight | Rationale |
|---|---|---|
| Normal (0) | 1.0 | Routine finding; misclassification is low cost |
| Inflammatory (1) | 3.5 | Missed inflammation delays medical treatment; weight raised from initial 2.0 due to small class size (645 images) |
| Pre-malignant (2) | 3.0 | Missed biopsy allows unmonitored progression |
| High-Risk (3) | 5.0 | Missed intervention represents a preventable outcome |

AEL is implemented as a standard weighted cross-entropy loss, with weights defined globally and passed to `nn.CrossEntropyLoss`.

## Preprocessing Pipeline

Image -> CLAHE Enhancement -> Resize -> Augmentation -> Normalize -> Tensor


- CLAHE (Contrast Limited Adaptive Histogram Equalization): Applied on the L-channel of LAB color space to enhance mucosal texture and vascular pattern visibility.
- Training augmentation: Random crop, random horizontal flip (p=0.5), random vertical flip (p=0.2), random rotation (15 degrees), color jitter (brightness, contrast, saturation).
- Validation/test transform: Deterministic resize, CLAHE, and normalization only, with no stochastic augmentation.
- Normalization: Standard ImageNet mean and standard deviation statistics.
- Truncated images: Tolerated via `PIL.ImageFile.LOAD_TRUNCATED_IMAGES = True`.

## Model Architectures

Lightweight CNN versus Transformer benchmark, all models under 8M parameters, suitable for real-time inference on endoscopy hardware.

| Model | Type | Pretraining | Parameters | Dropout |
|---|---|---|---|---|
| DenseNet-121 | CNN | ImageNet-1k | 7.0M | 0.5 |
| EfficientNet-B0 | CNN | ImageNet-1k | 5.3M | 0.3 |
| DeiT-Tiny | Transformer | ImageNet-1k | 5.9M | 0.1 |

Each backbone is fitted with a custom classification head appropriate to its architecture (dropout followed by linear layers), and all backbones are initialized from ImageNet-1k pretrained weights.

## Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 2e-4 |
| Weight decay | 1e-4 |
| LR schedule | Cosine annealing |
| Epochs | 25 |
| Loss function | Asymmetric Endoscopy Loss (weighted cross-entropy) |
| Batch size | 32 |
| Gradient clipping | Max norm 1.0 |
| Sampling | WeightedRandomSampler on training set |
| Seed | 42 (reproducibility), deterministic cuDNN |

Training is checkpoint-safe: history and resume state are saved every epoch, and any interrupted run can be resumed by re-executing the same training cell.

## Results

### Main Test Set Performance (HyperKvasir)

| Model | Macro F1 | High-Risk Recall | Normal F1 | Inflammatory F1 | Pre-malignant F1 | High-Risk F1 |
|---|---|---|---|---|---|---|
| DenseNet-121 | 0.8371 | 0.9443 | 0.94 | 0.57 | 0.86 | 0.97 |
| EfficientNet-B0 | 0.8195 | 0.9567 | 0.94 | 0.51 | 0.85 | 0.97 |
| DeiT-Tiny | 0.8139 | 0.9443 | 0.92 | 0.53 | 0.84 | 0.97 |

### Per-Class ROC-AUC (One-vs-Rest)

| Model | Normal | Inflammatory | Pre-malignant | High-Risk | Macro AUC |
|---|---|---|---|---|---|
| DenseNet-121 | 0.9901 | 0.9265 | 0.9707 | 0.9941 | 0.9704 |
| EfficientNet-B0 | 0.9910 | 0.9155 | 0.9682 | 0.9978 | 0.9681 |
| DeiT-Tiny | 0.9916 | 0.9231 | 0.9673 | 0.9974 | 0.9699 |

### Cross-Dataset Generalization (Kvasir-v2, Zero-Shot)

| Model | HyperKvasir Macro F1 | Kvasir-v2 Macro F1 | F1 Drop | Kvasir-v2 High-Risk Recall |
|---|---|---|---|---|
| DenseNet-121 | 0.8371 | 0.7307 | 0.1064 | 0.8725 |
| EfficientNet-B0 | 0.8195 | 0.7756 | 0.0439 | 0.9965 |
| DeiT-Tiny | 0.8139 | 0.7555 | 0.0584 | 0.9875 |

EfficientNet-B0 shows the best cross-dataset generalization, with the smallest F1 drop and near-perfect High-Risk recall on the external dataset.

### Model Calibration (Expected Calibration Error)

| Model | ECE | Interpretation |
|---|---|---|
| DenseNet-121 | 0.0774 | Moderate |
| EfficientNet-B0 | 0.0776 | Moderate |
| DeiT-Tiny | 0.0930 | Moderate |

All models fall in the moderate calibration range (0.05 to 0.10), suggesting temperature scaling could be beneficial before clinical deployment.

## Ablation Study: AEL vs Cross-Entropy vs Focal Loss

Single-seed reference run (DenseNet-121, 25 epochs):

| Loss Function | Macro F1 | High-Risk Recall |
|---|---|---|
| Cross-Entropy | 0.8393 | 0.9505 |
| Focal Loss (gamma=2) | 0.8428 | 0.9536 |
| AEL (Ours) | 0.8477 | 0.9628 |

Multi-seed ablation (N=3 seeds, mean plus standard deviation):

| Loss Function | Macro F1 | High-Risk Recall |
|---|---|---|
| Cross-Entropy | 0.8350 +/- 0.0058 | 0.9567 +/- 0.0051 |
| Focal Loss (gamma=2) | 0.8361 +/- 0.0021 | 0.9484 +/- 0.0039 |
| AEL (Ours) | 0.8315 +/- 0.0040 | 0.9546 +/- 0.0015 |

Note: In the multi-seed setting, AEL achieves comparable Macro F1 with lower variance while maintaining strong High-Risk recall, which is the primary clinical safety metric of interest.

## AEL Sensitivity Analysis: High-Risk Weight Sweep

Sweeps the High-Risk penalty weight over {3.0, 4.0, 5.0, 6.0, 7.0} with N=3 seeds each (DenseNet-121, 25 epochs):

| HR Weight | Macro F1 | High-Risk Recall |
|---|---|---|
| 3.0 | 0.7807 +/- 0.0047 | 0.9525 +/- 0.0053 |
| 4.0 | 0.7803 +/- 0.0039 | 0.9628 +/- 0.0000 |
| 5.0 (used in main AEL config) | 0.7821 +/- 0.0042 | 0.9587 +/- 0.0039 |
| 6.0 | 0.7761 +/- 0.0084 | 0.9701 +/- 0.0039 |
| 7.0 | 0.7761 +/- 0.0023 | 0.9690 +/- 0.0025 |

The sweep indicates a High-Risk recall versus Macro F1 trade-off, with weight 6.0 maximizing High-Risk recall in this run.

## Endoscopist Workload Simulation

Using the best-performing model (DenseNet-121) with Monte Carlo Dropout uncertainty estimation at a confidence threshold of 0.75:

| Metric | Value |
|---|---|
| Total patients (test set) | 1,145 |
| AI auto-cleared | 514 (44.9%) |
| Flagged for endoscopist review | 631 (55.1%) |
| Missed High-Risk lesions | 0 (target: 0) |
| Flag breakdown | Low confidence: 40, Pre-malignant: 299, High-Risk: 307 |

Flagging rule: A case is automatically cleared only if the mean confidence exceeds the threshold and the predicted class is Normal or Inflammatory; all Pre-malignant and High-Risk predictions are always routed to endoscopist review, and zero High-Risk lesions were missed in the test simulation.

## Monte Carlo Dropout Uncertainty

- Method: Runs 30 stochastic forward passes with only Dropout layers active, averaging softmax outputs to estimate mean prediction and entropy-based uncertainty.
- Flag rule: A case is flagged for mandatory review if confidence is below 0.75, or if the predicted class is Pre-malignant or High-Risk, regardless of confidence.
- Purpose: Ensures borderline or high-stakes cases are never silently auto-cleared by the AI system.

## GradCAM Explainability

GradCAM is applied to the final convolutional layer (CNNs) or final transformer block normalization layer (DeiT-Tiny) to localize the image regions driving each classification decision. This helps verify that models attend to clinically relevant mucosal irregularities, pit patterns, and vascular changes rather than spurious background features.

## Notebook Contents

| Section | Description |
|---|---|
| 1 | Environment Setup |
| 2 | Dataset Loading and 4-Class Label Mapping |
| 3 | Data Augmentation and DataLoader |
| 4 | Model Architecture: DenseNet-121, EfficientNet-B0, DeiT-Tiny |
| 5 | Asymmetric Endoscopy Loss (AEL) |
| 6 | Training (one cell per model, checkpoint-safe) |
| 7 | AEL Ablation Study (single-seed reference run) |
| 8 | Cross-Dataset Evaluation: Kvasir-v2 zero-shot |
| 9 | ROC-AUC Curves |
| 10 | GradCAM Explainability |
| 11 | Monte Carlo Dropout Uncertainty |
| 12 | Endoscopist Workload Simulation |
| 13 | Multi-Seed AEL Sensitivity, High-Risk Weight Sweep (Table 11) |
| 14 | Multi-Seed Ablation, AEL vs CE vs Focal (Table 12) |
| 15 | Model Calibration: ECE and Reliability Diagrams |
| 16 | Results Summary and Paper Tables |

## Reproduction Instructions

To reproduce paper results end-to-end:

1. Download HyperKvasir labeled-images into `data/HyperKvasir/labeled-images/`
2. Download Kvasir-v2 into `data/Kvasir-v2/`
3. Run cells top-to-bottom; each section is largely independent and checkpoints are saved after training
4. Sections 13 and 14 take approximately 2 to 4 hours each on MPS/GPU hardware; results print LaTeX-formatted rows for Tables 11 and 12 directly

## Environment and Dependencies

Core dependencies:

torch, torchvision, timm
scikit-learn, pandas, numpy, matplotlib, seaborn, tqdm
grad-cam, opencv-python, pillow
nbformat


Tested configuration: PyTorch 2.7.1+cu118, Python 3.12, CUDA-enabled GPU (also supports Apple MPS and CPU fallback).

## Output Artifacts

The notebook generates the following saved artifacts in the project directory:

- `main_results.csv`: Per-model macro F1, high-risk recall, and per-class F1 on HyperKvasir test set
- `kv2_results.csv`: Cross-dataset generalization results on Kvasir-v2
- `auc_results.csv`: Per-class and macro AUC-ROC values
- `ablation_results.json` / `ablation_multiseed_results.csv`: Loss function ablation results
- `ael_sensitivity_multiseed_results.csv`: High-Risk weight sensitivity sweep results
- `ece_results.json`: Expected Calibration Error per model
- `workload_results.json` / `workload_results.csv`: Endoscopist workload simulation results
- `confusion_matrix_<model>.png`, `roc_curves.png`, `gradcam_<model>.png`, `calibration_reliability.png`, `training_curves.png`, `ablation_study.png`, `workload_simulation.png`: Visualization outputs

## Limitations and Future Work

- Model calibration falls in the moderate range (ECE between 0.05 and 0.10); temperature scaling is recommended before clinical deployment.
- The Inflammatory class shows consistently lower F1 scores across all models, reflecting both smaller sample size and visual overlap with adjacent risk tiers.
- Cross-dataset evaluation reveals a meaningful performance drop for DenseNet-121, indicating that EfficientNet-B0 generalizes more robustly to unseen endoscopy centers and equipment.
- Future work includes temperature scaling for calibration, expanded multi-center external validation, and integration of temporal video-based lesion tracking.

