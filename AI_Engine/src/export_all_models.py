"""
MicroMarvin - Model Export Script
=================================
This script converts trained Keras models (.h5) into TensorFlow Lite (.tflite) format.

KEY FEATURES:
1. Exports both Float32 (for PC debugging) and INT8 (for STM32 deployment) versions.
2. Performs Post-Training Quantization (PTQ) to compress models by ~4x.
3. Uses a representative dataset for calibration to ensure minimal accuracy loss.

Usage:
    python export_all_models.py
"""
import tensorflow as tf
import numpy as np
import os


# --- Configuration --- #
BASE_DIR = "../"
# Path to the processed training data (used for quantization calibration)
DATA_PATH = os.path.join(BASE_DIR, "dataset/processed/X_train.npy")
MODEL_DIR = os.path.join(BASE_DIR, "models/")

# List of model names (without .h5 extension) to process
MODELS_TO_EXPORT = [
    "kws_model",
    "tiny_wake_word"
]

print("Loading data...")
try:
	# Load training data to build the representative dataset
    X_train = np.load(DATA_PATH)
except Exception as e:
    print(f"Error with data loading! {e}")

def representative_data_gen():
    """
    Generator function for Post-Training Quantization.
    
    It randomly selects 100 samples from the training dataset. These samples are
    fed into the TFLite converter to measure the dynamic range of activations
    and calculate accurate Scale and ZeroPoint values for INT8 quantization.
    
    NOTE: Using real data (instead of random noise) is crucial for preserving model accuracy.
    """
    num_calibration_steps = 100
    # Randomly sample indices to ensure diverse coverage
    indices = np.random.choice(len(X_train), 100)
    
    for i in indices:
        # Add batch dimension: (32, 20) -> (1, 32, 20)
        # TFLite converter expects [Batch, Time, Features] format
        input_value = np.expand_dims(X_train[i], axis=0).astype(np.float32)
        yield [input_value]

def export_model(model_name):
    """
    Converts a single .h5 model to .tflite formats (Float32 & INT8).
    """
    h5_path = os.path.join(MODEL_DIR, f"{model_name}.h5")
    if not os.path.exists(h5_path):
        print(f"skip：cannot find {h5_path}")
        return

    print(f"\n==========================================")
    print(f"Processing Model: {model_name}")
    print(f"==========================================")
    
    # Load the trained Keras model
    model = tf.keras.models.load_model(h5_path)

    # ---------------------------------------------------------
    # 1. Export Float32 Model
    # ---------------------------------------------------------
    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    tflite_float = converter.convert()

    float_path = os.path.join(MODEL_DIR, f"{model_name}_float32.tflite")
    with open(float_path, "wb") as f:
        f.write(tflite_float)
    print(f"  --> Float32 saved: {len(tflite_float)/1024:.2f} KB")

    # ---------------------------------------------------------
    # 2. Export INT8 Model
    # ---------------------------------------------------------
    converter = tf.lite.TFLiteConverter.from_keras_model(model)

	# Enable optimizations (quantization)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

	# Provide calibration data
    converter.representative_dataset = representative_data_gen

	# Enforce full integer quantization for all operations
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    
	# Enforce input and output tensors to be int8 (crucial for STM32 compatibility)
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    tflite_quant = converter.convert()

    int8_path = os.path.join(MODEL_DIR, f"{model_name}_quantized.tflite")
    with open(int8_path, "wb") as f:
        f.write(tflite_quant)
    print(f"  --> INT8    saved: {len(tflite_quant)/1024:.2f} KB")

if __name__ == "__main__":
    for m in MODELS_TO_EXPORT:
        export_model(m)
    print("\nAll models exported!")
