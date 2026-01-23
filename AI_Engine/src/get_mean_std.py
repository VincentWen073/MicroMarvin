"""
MicroMarvin - Normalization Parameter Exporter
==============================================
This helper script reads the saved Mean and Standard Deviation (Std) values 
from the pre-processed datasets and formats them into C preprocessor macros.

PURPOSE:
    To ensure the Z-Score normalization performed on the STM32 (C code) 
    uses the EXACT same statistics as the model training phase (Python).

USAGE:
    1. Run `process_dataset.py` to generate the .npy files.
    2. Run this script.
    3. Copy the output directly into `main.c` (USER CODE BEGIN PD section).

OUTPUT FORMAT:
    #define {NAME}_MEAN  (val)
    #define {NAME}_STD   (val)
"""
import numpy as np
import os

# Configuration: Map the target C macro prefix to the dataset statistics file
PATHS = {
    "WW": "../dataset/processed_wake_word/mean_std.npy",
    "KWS":   "../dataset/processed/mean_std.npy"
}

print("\n/* Copy these lines to main.c USER CODE BEGIN PD */")
for name, path in PATHS.items():
    if os.path.exists(path):
    	# Load the [Mean, Std] array saved during preprocessing
        data = np.load(path)
        
        # Format as C-style float literals with 'f' suffix
        # data[0] = Mean, data[1] = Standard Deviation
        print(f"#define {name}_MEAN  ({data[0]:.4f}f)")
        print(f"#define {name}_STD   ({data[1]:.4f}f)")
    else:
        print(f"// Warning: {name} file not found at {path}")
print("/* End */\n")
