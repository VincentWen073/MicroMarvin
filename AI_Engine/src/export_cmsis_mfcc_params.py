"""
MicroMarvin - DSP Parameter Exporter
====================================
This script generates the C header file `mfcc_params.h` required for the STM32 firmware.

It handles the critical "Bit-Exact" alignment between Python (Librosa) and C (CMSIS-DSP):
1. Exports the Hanning Window.
2. Generates the Mel Filterbank and adapts it to the CMSIS-DSP "Packed" FFT format
   (merging DC and Nyquist bins).
3. Converts the Mel Matrix into the specific "Sparse" format (Start indices, Lengths, Coefficients)
   required by the optimized `arm_mfcc_f32` function.
4. Exports the DCT Matrix.

Usage:
    Run this script before compiling the STM32 firmware to ensure DSP parameters match
    the training environment.
"""
import numpy as np
import librosa
from scipy.fftpack import dct

# ================= Configuration =================
SAMPLE_RATE = 16000
N_FFT = 512
HOP_LENGTH = 512
N_MELS = 20
N_MFCC = 20

def generate_c_array(array, name, dtype="float32_t"):
    """
    Helper function to format a NumPy array as a C language array string.
    """
    flat = array.flatten()
    c_str = f"const {dtype} {name}[{len(flat)}] = {{\n    "
    for i, val in enumerate(flat):
        if dtype == "float32_t":
            c_str += f"{val:.8f}f, "
        else:
            c_str += f"{val}, "
        if (i + 1) % 10 == 0:
            c_str += "\n    "
    c_str = c_str.rstrip(", \n    ") + "\n};\n"
    return c_str

print(f"--- Generating DSP Parameters for {SAMPLE_RATE}Hz ---")

# ---------------------------------------------------------
# 1. Hanning Window
# ---------------------------------------------------------
# We export this to ensure the windowing performed on the MCU is mathematically
# identical to the one used during Python training.
hanning_window = librosa.filters.get_window('hann', N_FFT)

# ---------------------------------------------------------
# 2. Mel Filterbank (Bit-Exact Alignment)
# ---------------------------------------------------------
# Librosa generates a filterbank with (N_FFT // 2) + 1 bins (e.g., 257 for 512 FFT).
# However, CMSIS-DSP `arm_rfft_fast_f32` uses a "Packed" format where 
# index 0 contains both the DC component and the Nyquist component.
# Therefore, we must merge the last bin (Nyquist) into the first bin (DC)
# to align with the hardware implementation.
mel_basis_raw = librosa.filters.mel(sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=N_MELS)
mel_basis_256 = np.zeros((20, 256))
mel_basis_256[:, 0] = mel_basis_raw[:, 0] + mel_basis_raw[:, 256]

# ---------------------------------------------------------
# 3. Convert to CMSIS-DSP Sparse Format
# ---------------------------------------------------------
# The `arm_mfcc_f32` function uses a sparse matrix representation to save CPU cycles.
# It requires three arrays:
# - filter_pos: Starting index of the non-zero values for each filter.
# - filter_len: Number of non-zero values for each filter.
# - filter_coeffs: A flattened array containing only the non-zero weights.
filter_pos = []
filter_len = []
filter_coeffs = []

# Iterate over the CORRECTED 256-bin matrix, not the raw one
for i in range(mel_basis_raw.shape[0]):
    row = mel_basis_raw[i]
    non_zero_indices = np.where(row > 0)[0]

    if len(non_zero_indices) > 0:
        start_idx = non_zero_indices[0]
        length = non_zero_indices[-1] - non_zero_indices[0] + 1

        filter_pos.append(start_idx)
        filter_len.append(length)
        filter_coeffs.extend(row[start_idx : start_idx + length])
    else:
        filter_pos.append(0)
        filter_len.append(0)

filter_pos = np.array(filter_pos, dtype=np.uint32)
filter_len = np.array(filter_len, dtype=np.uint32)
filter_coeffs = np.array(filter_coeffs, dtype=np.float32)

print(f"filterPos: {filter_pos}")
print(f"filterLen: {filter_len}")
print(f"Total Coeffs: {len(filter_coeffs)}")

# ---------------------------------------------------------
# 4. DCT Matrix
# ---------------------------------------------------------
# Standard Type-II DCT with Orthogonal Normalization
dct_matrix = dct(np.eye(N_MELS), type=2, axis=0, norm='ortho')[:N_MFCC]

# ---------------------------------------------------------
# 5. Write to Header File
# ---------------------------------------------------------
with open("mfcc_params.h", "w") as f:
    f.write("#ifndef MFCCPARAMS_H\n#define MFCC_PARAMS_H\n\n")
    f.write("#include \"arm_math.h\"\n\n")

    f.write(generate_c_array(hanning_window, "hanning_window_512"))
    f.write(generate_c_array(filter_pos, "filter_pos", dtype="uint32_t"))
    f.write(generate_c_array(filter_len, "filter_len", dtype="uint32_t"))
    f.write(generate_c_array(filter_coeffs, f"mel_filterbank{len(filter_coeffs)}"))
    f.write(generate_c_array(dct_matrix, f"dct_matrix_{N_MFCC}"))


    f.write(f"\n#define FRAME_LEN {N_FFT}\n")
    f.write(f"#define FRAME_STEP {HOP_LENGTH}\n")
    f.write(f"#define N_MELS {N_MELS}\n")
    f.write(f"#define N_MFCC {N_MFCC}\n")

    f.write("\n#endif // MFCC_PARAMS_H\n")

print("MFCC configuration exported to mfcc_params.h")
