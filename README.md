# Multimodal Emotion Recognition Under Heterogeneous Data Constraints

## Overview

This project explores multimodal emotion recognition using Speech, EEG, and fMRI data in the absence of a synchronized multimodal dataset.

Traditional multimodal emotion recognition systems require all modalities to be recorded from the same subject at the same time. In practice, publicly available datasets rarely provide synchronized Speech, EEG, and fMRI recordings with consistent emotion labels. This project investigates how heterogeneous datasets can be combined through a principled fusion strategy while explicitly acknowledging their limitations.

The system classifies emotions into **Happy** and **Sad** using:

- **Speech:** RAVDESS
- **EEG:** DEAP
- **fMRI:** NeuroEmo

The final model employs a **Prior-Informed Asymmetric Fusion** architecture in which Speech acts as the primary per-sample predictor while EEG and fMRI contribute calibrated population-level priors.

---

## Datasets

| Modality | Dataset | Label Source |
|-----------|----------|-------------|
| Speech | RAVDESS | Ground-truth emotion labels |
| EEG | DEAP | Derived from valence ratings |
| fMRI | NeuroEmo | Synthetic labels (project limitation) |

---

## Feature Engineering

### Speech (120 Features)

- MFCCs
- Chroma Features
- Zero Crossing Rate
- RMS Energy
- Spectral Centroid
- Mel Spectrogram Statistics

### EEG (353 Features)

- Delta, Theta, Alpha, Beta, Gamma Band Powers
- Alpha/Beta and Theta/Alpha Ratios
- Time-Domain Statistics
- Frontal Asymmetry Index (FAI)

### fMRI (9 Features)

- Voxel Intensity Statistics
- Distribution-Based Features
- Slice-Level Descriptive Measures

---

## Models

| Modality | Model |
|-----------|--------|
| Speech | Random Forest |
| EEG | Calibrated Random Forest |
| fMRI | Calibrated SVM (RBF) |

Class imbalance was addressed using:

- SMOTE
- Sample Weighting
- Class Weighting
- Probability Calibration

---

## Prior-Informed Asymmetric Fusion

A major challenge of this project was the absence of synchronized multimodal datasets.

Because Speech, EEG, and fMRI samples originate from different subjects and different datasets, direct sample-level fusion would be methodologically invalid.

To address this, the project introduces **Prior-Informed Asymmetric Fusion**:

1. Speech provides per-sample predictions.
2. EEG contributes a population-level prior.
3. fMRI contributes a population-level prior.
4. Priors are dampened toward a neutral 50/50 distribution.
5. Confidence-weighted gating controls modality influence.
6. Speech maintains a minimum contribution floor.

This design allows auxiliary modalities to provide contextual information without overwhelming the primary prediction source.

---

## Final Results (Version 9)

| Modality | Accuracy | F1 Score |
|-----------|----------|----------|
| Speech | 88.3% | 0.88 |
| EEG | 85.1% | 0.67 |
| fMRI | 31.2% | 0.31 |
| Fusion | 88.3% | 0.88 |

The final fusion architecture was intentionally designed to preserve Speech performance while incorporating EEG and fMRI as dampened population-level priors. Rather than forcing invalid cross-dataset sample fusion, the system prioritizes methodological correctness and transparency.

---

## Key Contributions

- Designed a multimodal emotion recognition pipeline using heterogeneous datasets.
- Developed a Prior-Informed Asymmetric Fusion architecture.
- Engineered over 480 handcrafted features across Speech, EEG, and fMRI modalities.
- Implemented calibration, confidence gating, and class-balancing techniques.
- Documented eleven iterative versions with detailed failure analysis and improvement tracking.
- Explicitly analyzed the limitations of synthetic labels and cross-dataset fusion.

---

## Repository Structure

```text
.
├── src/
│   └── final_model.py
│
├── results/
│   ├── plots/
│   └── confusion_matrices/
│
├── report/
│   └── ML_Model_Report.pdf
│
└── README.md
```

---

## Trained Models

GitHub's file-size limits prevent the trained model files from being stored directly in this repository.

**Download trained models here:**

🔗 https://drive.google.com/drive/folders/1SN9TpSC3D06A6jza0tA69KnySiKUtPGl?usp=sharing

---

## Limitations

- No publicly available synchronized Speech + EEG + fMRI dataset was available.
- NeuroEmo does not provide emotion labels; synthetic labels were used for exploratory analysis.
- Fusion performance is constrained by dataset heterogeneity and lack of subject alignment.
- The project is intended as a proof-of-concept and methodological investigation rather than a deployable clinical system.

---

## Report

The complete technical report included in this repository documents:

- Dataset preparation
- Feature extraction
- Model design
- Fusion architecture
- Experimental results
- Version history (v1–v11)
- Failure analysis and lessons learned

---

## Author

**Aaryan**

- GitHub: https://github.com/Aaryan047
- Engineering Student (Data Science)
- Machine Learning, Systems, and Security Enthusiast
