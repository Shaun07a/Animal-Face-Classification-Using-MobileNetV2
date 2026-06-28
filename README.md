# Animal Face Classification Using MobileNetV2

## Overview

This project implements an Animal Face Classification system using Deep Learning and Transfer Learning. The model is trained on the AFHQ (Animal Faces High Quality) dataset and can classify images into three categories:

- Cat
- Dog
- Wild

The project uses MobileNetV2 as the feature extractor and TensorFlow/Keras for model training. It also supports real-time webcam classification and image-based prediction.

---

## Features

- Animal face classification
- Transfer Learning using MobileNetV2
- Image prediction
- Real-time webcam classification
- Data augmentation
- Accuracy and loss visualization
- TensorFlow/Keras implementation
- OpenCV integration
- GitHub-ready project structure

---

## Dataset

Dataset Used:

AFHQ (Animal Faces High Quality)

Directory Structure

AFHQ/
```
train/
├── cat/
├── dog/
└── wild/

val/
├── cat/
├── dog/
└── wild/
```

Classes

| Class | Label |
|--------|-------|
| Cat | 0 |
| Dog | 1 |
| Wild | 2 |

---

## Technologies Used

- Python
- TensorFlow
- Keras
- MobileNetV2
- OpenCV
- NumPy
- Matplotlib

---

## Project Structure

```
Animal_Face_Classifier/
│
├── AFHQ/
│   ├── train/
│   └── val/
│
├── train.py
├── predict.py
├── webcam.py
├── model.keras
├── requirements.txt
└── README.md
```

---

## Installation

Clone the repository

```bash
git clone https://github.com/yourusername/Animal-Face-Classification-Using-MobileNetV2.git
```

Move into the project directory

```bash
cd Animal-Face-Classification-Using-MobileNetV2
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## Training

Run

```bash
python train.py
```

After training, the model will be saved as

```
model.keras
```

---

## Image Prediction

Run

```bash
python predict.py
```

Enter the image path when prompted.

Example output

```
Prediction : Dog

Confidence : 99.32%
```

---

## Webcam Classification

Run

```bash
python webcam.py
```

The webcam opens and continuously predicts whether the captured image belongs to:

- Cat
- Dog
- Wild

The prediction label and confidence score are displayed on the video stream.

Press **Q** to exit.

---

## Model Architecture

The project uses:

- MobileNetV2 (Pre-trained on ImageNet)
- Global Average Pooling Layer
- Dropout Layer
- Dense Softmax Output Layer

Transfer learning significantly reduces training time while improving classification performance.

---

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Image Size | 224 × 224 |
| Batch Size | 32 |
| Epochs | 10 |
| Optimizer | Adam |
| Learning Rate | 0.0001 |
| Loss Function | Categorical Crossentropy |

---

## Results

The model learns to classify animal faces into three categories using transfer learning.

Training produces:

- Training Accuracy
- Validation Accuracy
- Training Loss
- Validation Loss

Performance graphs are automatically displayed after training.

---

## Future Improvements

- Fine-tune MobileNetV2 for higher accuracy
- Add Grad-CAM visualization
- Deploy using Streamlit or Flask
- Export model to TensorFlow Lite
- Build an Android application
- Extend support to additional animal species

---

## Learning Outcomes

This project demonstrates:

- Image Classification
- Deep Learning
- Transfer Learning
- Data Augmentation
- Computer Vision
- TensorFlow/Keras
- OpenCV Integration
- Model Evaluation

---

## License

This project is intended for educational and learning purposes.
