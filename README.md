# MNIST Digit Classification

A complete end-to-end machine learning project for handwritten digit classification using the MNIST dataset.

The project implements and compares two neural network approaches:

- A fully connected neural network as a baseline model
- A Convolutional Neural Network (CNN)

The goal is to build a clean, reproducible machine learning pipeline and evaluate how a CNN performs compared with a traditional fully connected architecture on image data.

---

## Dataset

The project uses the MNIST handwritten digit dataset.

MNIST contains:

- 60,000 training images
- 10,000 test images
- Image size: 28 × 28 pixels
- 10 classes: digits 0–9

Each image is represented as a grayscale image.

---

## Project Pipeline

```text
MNIST Dataset
      │
      ▼
Data Loading
      │
      ▼
Data Exploration
      │
      ▼
Preprocessing
      │
      ▼
┌───────────────────────┐
│                       │
▼                       ▼
Baseline Model          CNN Model
│                       │
▼                       ▼
Evaluation              Evaluation
│                       │
└───────────┬───────────┘
            ▼
       Model Comparison
            │
            ▼
          Results