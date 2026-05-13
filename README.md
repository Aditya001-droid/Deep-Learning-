# 🖼️ CIFAR-10 Image Classification with CNNs

A deep learning project that progressively builds and improves Convolutional Neural Networks (CNNs) to classify images from the CIFAR-10 dataset into 10 categories.

---

## 📋 Table of Contents
- [About the Dataset](#about-the-dataset)
- [Project Structure](#project-structure)
- [Models Overview](#models-overview)
- [Techniques Used](#techniques-used)
- [Setup & Installation](#setup--installation)
- [Results](#results)

---

## 📦 About the Dataset

**CIFAR-10** is a benchmark image classification dataset consisting of:

| Split | Samples | Image Size |
|-------|---------|------------|
| Training | 50,000 | 32 × 32 × 3 (RGB) |
| Testing | 10,000 | 32 × 32 × 3 (RGB) |

**10 Classes:** ✈️ Airplane, 🚗 Car, 🐦 Bird, 🐱 Cat, 🦌 Deer, 🐶 Dog, 🐸 Frog, 🐴 Horse, 🚢 Ship, 🚚 Truck

### Preprocessing
- Pixel values normalized to `[0, 1]` by dividing by 255
- Labels reshaped from `(N, 1)` → `(N,)` for sparse categorical loss

---

## 📁 Project Structure

```
cifar10_project/
│
├── cifar10_project.ipynb   # Main notebook with all 4 models
└── README.md
```

---

## 🧠 Models Overview

### Model 1 — Baseline CNN
> Simple architecture to establish a performance baseline.

```
Conv2D(32) → MaxPooling → Flatten → Dense(512) → Dense(256) → Output(10)
```
- **Epochs:** 10
- **Validation:** 20% split
- **Optimizer:** Adam | **Loss:** Sparse Categorical Crossentropy

---

### Model 2 — Deeper CNN with Dropout
> Added depth and regularization to reduce overfitting.

```
[Conv2D(64) × 2 → MaxPool → Dropout(0.2)]
[Conv2D(128) × 2 → MaxPool → Dropout(0.2)]
→ Flatten → Dense(512) → Dense(256) → Output(10)
```
- **Epochs:** 30
- Dropout added to combat overfitting

---

### Model 3 — BatchNorm + He Initialization
> Added BatchNormalization for training stability.

```
[Conv2D(32) + BN] × 2 → MaxPool → Dropout(0.2)   (×4 blocks)
→ Flatten → Dense(1024) → Dense(1024) → Output(10)
```
- **Epochs:** 30
- `he_uniform` weight initializer for ReLU layers
- BatchNorm after every Conv layer

---

### Model 4 — Best Model with Data Augmentation ⭐
> Most robust model using progressive filters, GlobalAveragePooling, and augmentation.

```
Block 1: Conv2D(32) × 2 + BN → MaxPool → Dropout(0.2)
Block 2: Conv2D(64) × 2 + BN → MaxPool → Dropout(0.3)
Block 3: Conv2D(128) × 2 + BN → MaxPool → Dropout(0.4)
→ GlobalAveragePooling2D → Dense(512) → Dropout(0.5) → Output(10)
```
- **Epochs:** Up to 100 (with Early Stopping)
- **Data Augmentation:** rotation, shifts, horizontal flip, zoom
- **Callbacks:** Learning Rate Scheduler + Early Stopping
- Uses `GlobalAveragePooling2D` instead of Flatten

---

## 🛠️ Techniques Used

| Technique | Purpose |
|---|---|
| `Conv2D` + `MaxPooling2D` | Feature extraction & spatial downsampling |
| `BatchNormalization` | Faster, more stable training |
| `Dropout` (0.2 – 0.5) | Prevent overfitting |
| `He Uniform` Initializer | Better weight init for ReLU activations |
| `GlobalAveragePooling2D` | Reduces parameters vs. Flatten |
| `ImageDataGenerator` | Real-time data augmentation |
| LR Scheduler | Adaptive learning rate during training |
| Early Stopping | Stop training when validation plateaus |

---

## ⚙️ Setup & Installation

```bash
# Clone the repository
git clone https://github.com/your-username/cifar10-cnn.git
cd cifar10-cnn

# Install dependencies
pip install tensorflow numpy pandas matplotlib

# Launch the notebook
jupyter notebook cifar10_project.ipynb
```

### Requirements
- Python 3.8+
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib

---

## 📈 Results

Each model iteration improved upon the last by adding regularization, depth, and augmentation:

| Model | Key Feature | Epochs |
|-------|-------------|--------|
| Model 1 | Baseline | 10 |
| Model 2 | Dropout + Deeper | 30 |
| Model 3 | BatchNorm + He Init | 30 |
| Model 4 ⭐ | Augmentation + GAP + Callbacks | 100 |

Training and validation accuracy/loss curves were plotted after each model using `pd.DataFrame(history.history).plot()`.

---

## 🚀 Key Takeaways

- Simple CNNs overfit quickly on CIFAR-10 without regularization
- BatchNormalization + Dropout together significantly stabilize training
- Data augmentation is highly effective for small image datasets
- GlobalAveragePooling2D is a strong alternative to Flatten for reducing overfitting

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
