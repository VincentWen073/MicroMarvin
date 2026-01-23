"""
MicroMarvin - WAV to C Array Converter
======================================
This utility script converts a raw .wav audio file into a C header file (.h).
This allows audio samples (e.g., test recordings) to be embedded directly into the STM32 firmware for:
1. "Loopback" testing (validating the DSP pipeline without microphone hardware).
2. Debugging specific edge-case audio samples.

OUTPUT:
- Generates 'recording.h' containing a large 'int16_t' array.

Usage:
    Ensure 'recording.wav' exists and run: python wav_to_c.py
"""

import numpy as np
from scipy.io import wavfile

fs, audio = wavfile.read('recording.wav')

if audio.dtype != np.int16:
    audio = (audio * 32767).astype(np.int16)

print(f"Total samples: {len(audio)}")
print("Generating C code...")

c_code = f"const int16_t test_marvin_data[{len(audio)}] = {{\n"
for i, sample in enumerate(audio):
    c_code += f"{sample}, "
    if (i + 1) % 16 == 0:
        c_code += "\n"
c_code += "};\n"
c_code += f"const int TEST_DATA_LEN = {len(audio)};\n"

with open('recording.h', 'w') as f:
    f.write(c_code)

print("Done! Copy test_data.h to your STM32 project.")
