"""
MicroMarvin - TFLite Model Validation Script
============================================
This script tests the quantized TFLite model against a single raw audio file (e.g., a recording from the STM32).

PURPOSE:
1. Verifies the "Bit-Exact" alignment between Python DSP and STM32 DSP.
2. Manually simulates the quantization process (Float32 -> Int8) used on the MCU.
3. Checks the model's prediction confidence for specific audio samples.

Usage:
    python test_tflite_single.py
"""
import numpy as np
import tensorflow as tf
import librosa
from dsp_utils import arm_mfcc_official_sim, SAMPLE_RATE, N_MFCC, N_MELS, HOP_LENGTH, N_FFT
# ================= Configuration Area =================
TFLITE_MODEL_PATH = "../models/tiny_wake_word_quantized.tflite"
TEST_AUDIO_FILE = "snapshot_audio.wav"

# Global Normalization Statistics
# CRITICAL: These MUST match the values defined in 'main.c' on the STM32.
# These values were obtained from the training dataset generation process.
WW_MEAN = -0.9501
WW_STD = 8.5281

# Classification Labels
LABELS = ["marvin", "unknown", "silence"]

def test_single_file():
    """
    Loads the quantized model, processes a raw audio file, and prints the inference result.
    """
    # 1. Load the TFLite model and allocate tensors
    interpreter = tf.lite.Interpreter(model_path=TFLITE_MODEL_PATH)
    interpreter.allocate_tensors()

	# Get Quantization Parameters (Scale and Zero Point) directly from the model
    # These verify if the macros in 'main.c' are up to date.
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    input_scale, input_zp = input_details['quantization']
    output_scale, output_zp = output_details['quantization']

    print(f"Model Input Scale: {input_scale}, Zero Point: {input_zp}")

	# 2. Load Audio
    y, sr = librosa.load(TEST_AUDIO_FILE, sr=16000)

	# 3. Pad/Truncate to exactly 1 second (16384 samples / 32 frames)
    # This ensures dimensional alignment with the model input [1, 32, 20].
    TARGET_SAMPLES = 16384

    if len(y) < TARGET_SAMPLES:
        y = np.pad(y, (0, TARGET_SAMPLES - len(y)), mode='constant')
    else:
        y = y[:TARGET_SAMPLES]
    print("Raw Data:")
    print(y[:10]*32768)

	# 4. Feature Extraction (Frame -> MFCC)
    frames = librosa.util.frame(y, frame_length=512, hop_length=512).T
    mfcc_features = []
    for frame in frames:
        feat = arm_mfcc_official_sim(frame)
        mfcc_features.append(feat)

    mfcc_array = np.array(mfcc_features, dtype=np.float32)
    print("MFCC:")
    print(mfcc_array[:10])
    
    # 5. Normalization (Z-Score)
    # Matches the 'prepare_ai_input' logic on STM32
    norm_mfcc = (mfcc_array - WW_MEAN) / WW_STD

	# 6. Manual Quantization (Float -> Int8)
    # Formula: q = round(x / scale + zp)
    quant_input = np.round(norm_mfcc / input_scale + input_zp)

	# Clip to valid int8 range [-128, 127]
    quant_input = np.clip(quant_input, -128, 127).astype(np.int8)

	# Add Batch Dimension [32, 20] -> [1, 32, 20]
    input_data = np.expand_dims(quant_input, axis=0)

	# 7. Run Inference
    interpreter.set_tensor(input_details['index'], input_data)
    interpreter.invoke()

	# 8. Get Output and Dequantize (Int8 -> Float Probability)
    output_data = interpreter.get_tensor(output_details['index'])[0]

    probs = (output_data.astype(np.float32) - output_zp) * output_scale

	# 9. Print Results
    print("\n--- Inference Result ---")
    for i, label in enumerate(LABELS):
        print(f"{label:10}: {probs[i]:.4f} (Raw Int8: {output_data[i]})")

    prediction = LABELS[np.argmax(probs)]
    print(f"\nFinal Prediction: {prediction}")

if __name__ == "__main__":
    test_single_file()
