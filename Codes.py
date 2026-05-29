import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models

from torch.utils.data import Dataset
from torch.utils.data import DataLoader

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay

import matplotlib.pyplot as plt


# =====================================================
# CONFIGURATION
# =====================================================

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

IMAGE_SIZE = 224
SEQUENCE_LENGTH = 30
BATCH_SIZE = 4
EPOCHS = 50
LEARNING_RATE = 0.0001
HIDDEN_DIM = 256


# =====================================================
# CLASS MAP
# =====================================================

class_map = {
    'class0': 0,
    'class1': 1,
    'class2': 2,
    'class3': 3
}


# =====================================================
# PREPROCESSING
# =====================================================


def extract_frames(video_path):
    cap = cv2.VideoCapture(video_path)

    frames = []

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.resize(frame, (IMAGE_SIZE, IMAGE_SIZE))

        frame = frame / 255.0

        frames.append(frame)

    cap.release()

    if len(frames) == 0:
        frames = [np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3))]

    if len(frames) < SEQUENCE_LENGTH:
        padding = [frames[-1]] * (SEQUENCE_LENGTH - len(frames))
        frames.extend(padding)

    frames = frames[:SEQUENCE_LENGTH]

print(f'Final Test Accuracy: {final_accuracy:.4f}')




