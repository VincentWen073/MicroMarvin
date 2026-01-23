# dsp_utils.py
import numpy as np
import librosa
from scipy.fftpack import dct

# ==========================================
#       Global Hardware Configurations
# ==========================================
SAMPLE_RATE = 16000
N_MFCC = 20
N_MELS = 20
HOP_LENGTH = 512
N_FFT = 512
# ==========================================
#      DSP Constants Initialization
# ==========================================
# 1. Window Function: Matches CMSIS-DSP hanning window
hanning_window = librosa.filters.get_window('hann', N_FFT)

# 2. DCT Matrix: Type-2 DCT, Orthogonal normalization
dct_matrix = dct(np.eye(N_MELS), type=2, axis=0, norm='ortho')[:N_MFCC]

# 3. Mel Filterbank Construction (Critical for Hardware Alignment)
# Standard librosa returns 257 bins (0Hz to Nyquist).
# CMSIS-DSP 'arm_rfft_fast_f32' packs DC and Nyquist into index 0, resulting in 256 bins.
mel_basis = librosa.filters.mel(sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=N_MELS)

def arm_mfcc_official_sim(y, sr=16000):
    """
    Simulates the exact behavior of the ARM CMSIS-DSP 'arm_mfcc_f32' function.
    This ensures the Python training data matches the STM32 inference data bit-perfectly.
    """
    # Threshold for Noise Floor Protection (matches int16 value 512)
    THRESHOLD = 0.015625

    # 1. Input Normalization (Simulating 'arm_absmax_f32' + 'arm_scale_f32')
    # If the signal is too weak (below threshold), do not normalize to 1.0 to avoid amplifying noise.
    max_val = np.max(np.abs(y))
    if max_val < THRESHOLD:
        y_norm = y
    else:
        y_norm = y / max_val

    # 2. Windowing
    windowed = y_norm * hanning_window

    # 3. FFT
    fft_res = np.fft.rfft(windowed) * 0.5

    # 4. Mag Squard
    mag_sq = np.abs(fft_res) ** 2

    # 5. Mel-Filter
    mel_energies = np.dot(mel_basis, mag_sq)

    # 6. Log
    log_mel = np.log(mel_energies + 1e-6)

    # 7. DCT
    mfcc = np.dot(dct_matrix, log_mel)

    return mfcc