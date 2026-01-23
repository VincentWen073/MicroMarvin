"""
MicroMarvin - Model Evaluation Script
=====================================
This script benchmarks the accuracy of trained models to quantify the loss
introduced by INT8 quantization.

It compares:
1. Float32 Keras Model (.h5) - The "Gold Standard" baseline.
2. INT8 Quantized TFLite Model (.tflite) - The actual model running on STM32.

KEY LOGIC:
- Loads the test dataset (X_test, Y_test).
- Performs manual quantization (Float -> Int8) on test samples to match
  the hardware input requirements of the TFLite interpreter.
- Generates a comparison table.
"""

import tensorflow as tf
import numpy as np
from tqdm import tqdm

BASE_DIR = "../"
RESULTS = []


def evaluate_h5(model_path, x_test, y_test, task_name):
    """
    Evaluates the standard Float32 Keras model.
    Acts as the baseline accuracy for comparison.
    """
    print(f"\n--- Evaluate H5 model ({task_name}) ---")
    try:
        # Load the full Keras model
        model = tf.keras.models.load_model(model_path)

        # Built-in evaluation (fast and accurate)
        loss, acc = model.evaluate(x_test, y_test, verbose=0)

        print(f"H5 Accuracy: {acc * 100:.2f}%")
        RESULTS.append({"Task": task_name, "Format": "Float32 (H5)", "Accuracy": f"{acc * 100:.2f}%"})
    except Exception as e:
        print(f"Cannot load H5: {e}")


def evaluate_tflite(model_path, x_test, y_test, task_name):
    """
    Evaluates the Quantized INT8 TFLite model.
    Performs manual input quantization to simulate MCU behavior.
    """
    print(f"\n--- EVALUATE INT8 TFLite MODEL ({task_name}) ---")
    try:
        # 1. Load the TFLite interpreter
        interpreter = tf.lite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()

        # 2. Get IO details
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        # 3. Extract Quantization Parameters (Scale & Zero Point)
        # CRITICAL: These must match the parameters used in STM32 code.
        input_scale, input_zp = input_details[0]['quantization']

        # Check if the model expects INT8 inputs
        is_int8 = (input_details[0]['dtype'] == np.int8)

        correct = 0
        total = len(x_test)

        # 4. Run Inference loop
        for i in tqdm(range(total), desc="Inference"):
            sample = x_test[i]
            # Add Batch Dimension: (32, 20) -> (1, 32, 20)
            input_data = np.expand_dims(sample, axis=0)

            if is_int8:
                # --- MANUAL QUANTIZATION ---
                # Formula: q = (real_value / scale) + zero_point
                # We perform this here because X_test is Float32, but the model needs INT8.
                input_data = (input_data / input_scale) + input_zp

                # Clip to valid INT8 range [-128, 127] and cast
                input_data = np.clip(np.round(input_data), -128, 127).astype(np.int8)
            else:
                input_data = input_data.astype(np.float32)

            # 5. Invoke Interpreter
            interpreter.set_tensor(input_details[0]['index'], input_data)
            interpreter.invoke()
            output_data = interpreter.get_tensor(output_details[0]['index'])

            # 6. Check Prediction
            if np.argmax(output_data) == y_test[i]:
                correct += 1

        acc = correct / total
        print(f"INT8 Accuracy: {acc * 100:.2f}%")
        RESULTS.append({"Task": task_name, "Format": "INT8 (TFLite)", "Accuracy": f"{acc * 100:.2f}%"})

    except Exception as e:
        print(f"Cannot evaluate TFLite: {e}")


if __name__ == "__main__":

    # --- 1. Evaluate Command KWS (Multi-class) ---
    print("\n[Load KWS dataset...]")
    x_test_kws = np.load("../dataset/processed/X_test.npy")
    y_test_kws = np.load("../dataset/processed/Y_test.npy")

    evaluate_h5("../models/kws_model.h5", x_test_kws, y_test_kws, "Command KWS")
    evaluate_tflite("../models/kws_model_quantized.tflite", x_test_kws, y_test_kws, "Command KWS")

    # --- 2. Evaluate Wake Word (Binary/Tri-class) ---
    print("\n[Load Wake Word dataset...]")
    x_test_wake = np.load("../dataset/processed_wake_word/X_test.npy")
    y_test_wake = np.load("../dataset/processed_wake_word/Y_test.npy")

    evaluate_h5("../models/tiny_wake_word.h5", x_test_wake, y_test_wake, "Wake Word")
    evaluate_tflite("../models/tiny_wake_word_quantized.tflite", x_test_wake, y_test_wake, "Wake Word")

    # --- 3. Print Final Summary ---
    print("\n" + "=" * 50)
    print(f"{'Task':<15} | {'Format':<15} | {'Accuracy':<10}")
    print("-" * 50)
    for r in RESULTS:
        print(f"{r['Task']:<15} | {r['Format']:<15} | {r['Accuracy']:<10}")
    print("=" * 50)
