"""
Script to run all cells from lung_disease_detection.ipynb
Modified to work with CUDA 12.7 and TensorFlow 2.15
"""

import os
import sys

# Set environment variables to enable GPU with CUDA 12
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Reduce logging

print("=" * 80)
print("LUNG DISEASE DETECTION - STARTING EXECUTION")
print("=" * 80)

# Cell 3: Import libraries and setup
print("\n[Cell 3] Importing libraries and checking GPU...")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')

# TensorFlow imports
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50, EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization

# Scikit-learn imports
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import train_test_split
import shutil

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Check GPU availability
print("TensorFlow version:", tf.__version__)
gpus = tf.config.list_physical_devices('GPU')
print("GPU Available:", gpus)

# Configure GPU memory growth
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"[OK] Memory growth enabled for {len(gpus)} GPU(s)")
        print(f"[OK] GPU will be used for training")
    except RuntimeError as e:
        print(f"Warning: {e}")
        print("Continuing with CPU...")
else:
    print("[WARNING] No GPU detected. Training will use CPU (slower).")
    print("Note: Your system has CUDA 12.7, but TensorFlow 2.15 requires CUDA 11.8")
    print("To use GPU, upgrade to TensorFlow 2.16+ after freeing disk space.")

# Cell 11: Configuration
print("\n[Cell 11] Setting up configuration...")
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 25
NUM_CLASSES = 3

# Create directories
organized_dir = Path('./data/organized')
train_dir = organized_dir / 'train'
val_dir = organized_dir / 'val'
test_dir = organized_dir / 'test'

classes = ['COVID', 'Normal', 'Viral Pneumonia']

for split_dir in [train_dir, val_dir, test_dir]:
    for class_name in classes:
        (split_dir / class_name).mkdir(parents=True, exist_ok=True)

print("[OK] Dataset directories created")

print("\n" + "=" * 80)
print("SETUP COMPLETE - Ready to process data")
print("=" * 80)
print("\nNote: This script requires:")
print("1. Kaggle API credentials in ~/.kaggle/kaggle.json")
print("2. COVID-19 Radiography Database downloaded")
print("3. At least 10GB free disk space")
print("\nPlease download the dataset manually from:")
print("https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database")
print("\nThen extract it to: ./data/COVID-19_Radiography_Dataset/")
