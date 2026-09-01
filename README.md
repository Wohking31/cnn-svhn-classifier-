# 🔢 SVHN Digit Classifier with Convolutional Neural Networks

A modular, end-to-end deep learning project in Python utilizing TensorFlow and Keras to classify cropped street house numbers (`32 × 32` RGB images) from the **Street View House Numbers (SVHN)** dataset.

---

## 📌 1. Project Overview & Context

The **Street View House Numbers (SVHN)** dataset is obtained from Google Street View house number plates. Unlike clean handwritten benchmarks like MNIST, SVHN represents a significantly harder, real-world computer vision challenge due to:

- **Background Distractors:** Natural scene clutter, shadows, and surrounding partial numbers.
- **Color Channels:** `32 × 32 × 3` RGB inputs instead of single-channel grayscale.
- **Variability:** Diverse fonts, orientations, perspective distortions, and exposure levels.

This repository implements a production-grade, modular deep learning architecture with strict separation of concerns across data preparation, model construction, training, and evaluation.

---

## 📁 2. Repository Structure

```text
Street View House Numbers/
│
├── data/                      # Local storage for preprocessed .npy arrays (Git-ignored)
├── data_prep.py               # Module 1: Automated dataset fetch, preprocessing & splitting
├── model.py                   # Module 2: CNN network graph definition
├── train.py                   # Module 3: Model compilation, callbacks & fitting loop
├── evaluate.py                # Module 4: Metrics, classification report & confusion matrix
├── best_model.h5              # Saved checkpoint weights (Git-ignored if >100MB)
├── requirements.txt           # Environment dependency manifest
├── .python-version            # Runtime pin (Python 3.10 / 3.11)
├── .gitignore                 # Artifact & dataset exclusion rules
└── README.md                  # Project documentation
```
