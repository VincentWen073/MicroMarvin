"""
MicroMarvin - Wake Word Model Training Script
=============================================
This script trains a highly optimized "Tiny" Neural Network for always-on Wake Word detection (e.g., "Marvin").

MODEL ARCHITECTURE:
- "Tiny" DSCNN: Designed for ultra-low power consumption.
- Fewer filters (32/64) compared to the main KWS model to reduce RAM/Flash usage.
- Uses Depthwise Separable Convolutions for efficient inference on STM32.

KEY FEATURES:
- **Class Weighting**: Applies higher weight to the target wake word (Label 0) to handle dataset imbalance.
- **Aggressive Quantization Ready**: The architecture is designed to be robust against INT8 quantization.

INPUT:
- Preprocessed .npy files from 'preprocess_wake_word.py'.
- Input Shape: (32, 20) -> 1 second audio snippet.

OUTPUT:
- Saves the trained model as 'tiny_wake_word.h5'.
- Generates evaluation plots.

Usage:
    python train_wake_word.py
"""

import tensorflow as tf
import os
from tensorflow.keras import layers, models
import numpy as np
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# ================= Configuration =================
DATA_PATH = "../dataset/processed_wake_word"
MODEL_PATH = "../models"


def build_model(input_shape, num_classes):
    """
    Builds a "Tiny" DSCNN architecture for always-on keyword spotting.
    
    Design Philosophy:
    - Minimizes MACC (Multiply-Accumulate) operations to keep CPU usage low.
    - Reduced filter count (32/64) ensures the model fits in small SRAM regions.
    """

    model = models.Sequential([

        # Input Layer
        layers.Input(shape=input_shape),
        # First Block: Standard Conv1D (Low-level feature extraction)
        layers.Conv1D(32, kernel_size=3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),

        # Second Block: Separable Conv1D (Efficient mid-level features)
        # Increased filters (64) here to capture complex phoneme patterns of the wake word.
        layers.SeparableConv1D(64, kernel_size=3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2),

        # Third Block: Separable Conv1D (High-level features)
        layers.SeparableConv1D(32, kernel_size=3, padding='same', activation='relu'),
        # Aggregation: Global Average Pooling (Gap)
        # Reduces the feature map to a single vector, removing the need for a large Flatten layer.
        layers.GlobalAveragePooling1D(),

        # Classifier Head
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model


def train():
    """
    Main training pipeline for the Wake Word model.
    """
    # Labels corresponding to 'preprocess_wake_word.py'
    labels = ["marvin", "unknown", "silence"]

    # 1. Load Preprocessed Datasets
    X_train = np.load(os.path.join(DATA_PATH, "X_train.npy"))
    Y_train = np.load(os.path.join(DATA_PATH, "Y_train.npy"))
    X_val = np.load(os.path.join(DATA_PATH, "X_val.npy"))
    Y_val = np.load(os.path.join(DATA_PATH, "Y_val.npy"))
    X_test = np.load(os.path.join(DATA_PATH, "X_test.npy"))
    Y_test = np.load(os.path.join(DATA_PATH, "Y_test.npy"))

    num_classes = len(np.unique(Y_train))

    # 2. Build and Compile Model
    model = build_model(X_train.shape[1:], num_classes)

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    model.summary()

    # 3. Handle Class Imbalance
    # Since "Marvin" samples are fewer than "Unknown" (background noise/speech),
    # we assign a higher weight (3.0) to the target class (Label 0) to penalize misses more heavily.
    class_weights = {0: 3.0, 1: 1.0, 2: 1.0}

    # 4. Train Model
    history = model.fit(X_train, Y_train,
                        validation_data=(X_val, Y_val),
                        epochs=50,
                        batch_size=64,
                        callbacks=[
                            # Reduce learning rate if validation loss plateaus
                            tf.keras.callbacks.ReduceLROnPlateau(
                                monitor='val_loss',
                                factor=0.2,
                                patience=3,
                                verbose=1,
                                min_lr=1e-6
                            ),
                            # Stop training early if no improvement to prevent overfitting
                            tf.keras.callbacks.EarlyStopping(
                                monitor='val_loss',
                                patience=6,
                                verbose=1,
                                restore_best_weights=True
                            )
                        ],
                        class_weight=class_weights  # Apply weights
                        )

    # 5. Save Model
    model.save(os.path.join(MODEL_PATH, "tiny_wake_word.h5"))

    # 6. Evaluate and Visualize
    Y_pred = model.predict(X_test)
    Y_pred_classes = np.argmax(Y_pred, axis=1)

    # Confusion Matrix
    cm = confusion_matrix(Y_test, Y_pred_classes)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=labels, yticklabels=labels)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.savefig("../models/wake_word_confusion_matrix.png")

    plot_history(history)


def plot_history(history):
    """
    Plots training accuracy and loss history.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # Accuracy Plot
    ax1.plot(history.history['accuracy'], label='Train Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Val Accuracy')
    ax1.set_title('Accuracy vs. Epochs')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Accuracy')
    ax1.legend()

    # Loss Plot
    ax2.plot(history.history['loss'], label='Train Loss')
    ax2.plot(history.history['val_loss'], label='Val Loss')
    ax2.set_title('Loss vs. Epochs')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Loss')
    ax2.legend()

    plt.savefig("../models/wake_word_history_plot.png")


if __name__ == "__main__":
    train()
