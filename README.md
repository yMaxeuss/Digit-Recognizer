# Digit Recognizer (From Scratch in NumPy)

A multi-layer perceptron (MLP) built from scratch using **NumPy** to classify handwritten digits (`0–9`) without high-level deep learning frameworks, achieving **~97.5% test accuracy**. Includes a single-variable toggle to switch between **Adam** and **SGD with Momentum**.

## Dataset (`train.csv`)

This model trains on the **Kaggle Digit Recognizer** dataset (`train.csv`, ~75 MB):

* **Source:** Download `train.csv` from the [Kaggle Digit Recognizer Competition](https://www.kaggle.com/competitions/digit-recognizer/data) and place it inside the `DigitRecognition` folder.
* **Format:** 42,000 grayscale images (`28×28` pixels = 784 features per row) with a `label` column (`0–9`).
* **Train / Test Split:** Automatically shuffled and split in `main.py` into 33,600 training samples (80%) and 8,400 test samples (20%).

## Network Architecture

* **Input Layer:** `784` nodes (flattened `28×28` pixel intensities)
* **Hidden Layer 1:** `128` neurons — **ReLU** activation (He initialization)
* **Hidden Layer 2:** `64` neurons — **ReLU** activation (He initialization)
* **Output Layer:** `10` neurons — **Softmax** activation
* **Loss Function:** Categorical Cross-Entropy

## Requirements & Usage

Install dependencies (`numpy` and `pandas`) and run `main.py`:
