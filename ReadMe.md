# Handwritten Digit Recognizer (MNIST CNN)

A convolutional neural network that classifies handwritten digits (0–9) from the MNIST dataset, achieving **99.24% test accuracy**.

## Overview

This notebook loads the MNIST dataset, preprocesses the images, trains a CNN from scratch, and evaluates it with a classification report, confusion matrix, and misclassification analysis. It also includes an experimentation section exploring model improvements (BatchNormalization, learning rate tuning, EarlyStopping).

## Dataset

- **Source:** MNIST (loaded directly via `tensorflow.keras.datasets.mnist`)
- **Training set:** 54,000 images (after carving out a validation split)
- **Validation set:** 6,000 images
- **Test set:** 10,000 images
- **Image size:** 28 × 28 grayscale, reshaped to 28 × 28 × 1 for CNN input, pixel values normalized to [0, 1]
- **Labels:** one-hot encoded across 10 classes (digits 0–9)

## Model Architecture

A simple CNN built with `Sequential`:

- Conv2D(32, 3×3, ReLU) → MaxPooling2D(2×2)
- Conv2D(64, 3×3, ReLU) → MaxPooling2D(2×2)
- Flatten
- Dense(128, ReLU) → Dropout(0.5)
- Dense(10, softmax)

**Optimizer:** Adam
**Loss:** Categorical cross-entropy
**Training:** 10 epochs, batch size 128

## Results

| Metric | Score |
|---|---|
| Final training accuracy | 99.13% |
| Final validation accuracy | 99.18% |
| **Test accuracy** | **99.24%** |

Per-class precision, recall, and F1-score are all ~0.99 across all 10 digits — performance is consistently strong with no weak classes.

**Most common misclassifications:**
| True | Predicted | Count |
|---|---|---|
| 7 | 9 | 7 |
| 4 | 9 | 5 |
| 9 | 4 | 4 |
| 5 | 3 | 4 |
| 2 | 7 | 3 |

Errors mostly occur between visually similar digit pairs (7/9, 4/9), which is expected for ambiguous handwriting.

## Project Structure (Notebook Sections)

1. **Setup** — imports and warning suppression
2. **Load MNIST Dataset** — fetches train/test splits
3. **Preprocessing** — normalizes pixel values, reshapes for CNN input, one-hot encodes labels, splits off a validation set
4. **Data Samples** — visualizes sample digits and plots the class distribution
5. **CNN Architecture** — builds and compiles the model
6. **Model Training** — trains for 10 epochs and saves the model (`digit_recognizer_model.h5`)
7. **Evaluation** — classification report, confusion matrix, accuracy/loss curves
8. **Misclassification Analysis** — visualizes wrongly predicted digits and tabulates the most common error pairs
9. **Model Improvement Experiments** — BatchNormalization, learning rate tuning (Adam @ 0.0005), and EarlyStopping (patience=3) for further tuning

## Requirements

```
tensorflow
numpy
matplotlib
seaborn
scikit-learn
```

Install with:
```bash
pip install tensorflow numpy matplotlib seaborn scikit-learn
```

## Usage

1. Open the notebook in Jupyter/Colab.
2. Run all cells in order — MNIST downloads automatically through Keras, no external dataset setup needed.
3. Training takes a few minutes on CPU, faster on GPU (~40s/epoch on GPU for 10 epochs).
4. The trained model is saved as `digit_recognizer_model.h5`.

## Notes

- The improvement section (BatchNormalization, tuned learning rate, EarlyStopping) is set up as an experimental extension — rerun those cells if you want to compare against the baseline CNN's 99.24% test accuracy.
- Model is saved in the legacy HDF5 (`.h5`) format; consider switching to the native Keras format (`model.save('digit_recognizer_model.keras')`) to avoid the deprecation warning.
