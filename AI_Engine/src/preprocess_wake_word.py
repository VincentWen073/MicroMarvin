"""
MicroMarvin - Wake Word Data Preprocessing Script
=================================================
This script processes raw audio files into MFCC features specifically for Wake Word detection (e.g., "Marvin").

KEY FEATURES:
1. **Hardware-Aligned DSP**: Uses `arm_mfcc_official_sim` to bit-perfectly mimic the STM32 CMSIS-DSP library.
   - Includes custom scaling, packed format handling, and 256-bin Mel alignment.
   - Removes AbsMax normalization (matches user's modified C implementation).
2. **Dataset Generation**: 
   - Handles positive samples ("Marvin").
   - Handles negative samples (Unknown words, Silence).
   - Applies data augmentation (noise injection) to the training set.
3. **Normalization**: Computes global Mean and Std for on-device Z-Score normalization.

Usage:
    Ensure dataset is in `../dataset/raw` and run: python preprocess_wake_word.py
"""

import os
import librosa
import librosa.feature
import random
import numpy as np
from tqdm import tqdm
from dsp_utils import arm_mfcc_official_sim, SAMPLE_RATE, N_MFCC, N_MELS, HOP_LENGTH, N_FFT

# ==========================================
#               Configuration
# ==========================================
DATASET_PATH = "../dataset/raw"
SAVE_PATH = "../dataset/processed_wake_word"
NOISE_PATH = "../dataset/raw/_background_noise_"

# Define target Wake Word (Label 0)
TARGET_WORDS = ["marvin"]

# Audio Parameters
DURATION = 1.0
RANDOM_SEED = 20000703

def load_list(file_path):
    """Loads a list of file paths from a text file."""
    with open(file_path, 'r') as f:
        return [os.path.normpath(line.strip()) for line in f.readlines()]


def add_noise(y, noise_level=0.005):
    """
    Augments audio by adding random background noise from the noise dataset.
    This improves model robustness against real-world environments.
    """
    noise_paths = [os.path.join(NOISE_PATH, f) for f in os.listdir(NOISE_PATH) if f.endswith('.wav')]
    noises = [librosa.load(p, sr=SAMPLE_RATE)[0] for p in noise_paths]
    noise = random.choice(noises)

    # Pick a random segment from the noise file
    if len(noise) > len(y):
        start = random.randint(0, len(noise) - len(y) - 1)
        noise_segment = noise[start: start + len(y)]
    else:
        noise_segment = np.pad(noise, (0, len(y) - len(noise)), mode='wrap')

    return y + noise_segment * noise_level

def extract_mfcc(file_path, augment):
    """
    Loads audio, handles padding, and extracts MFCC features using the hardware simulator.
    """
    try:
        # Load audio with Librosa (default normalizes to -1.0 to 1.0)
        y, sr = librosa.load(file_path, sr=SAMPLE_RATE)

        # Apply data augmentation (add noise) if enabled (Training set only)
        if augment and random.random() > 0.5:
            y = add_noise(y, noise_level=random.uniform(0.001, 0.008))

        # Pad or truncate to ensure exactly 1 second (16000 samples)
        if len(y) < SAMPLE_RATE:
            y = np.pad(y, (0, SAMPLE_RATE - len(y)), mode='constant')
        else:
            y = y[:SAMPLE_RATE]

        # Frame the signal: 512 samples per frame, 512 hop (no overlap)
        frames = librosa.util.frame(y, frame_length=N_FFT, hop_length=HOP_LENGTH)
        frames = frames.T
        mfccs_list = []
        for frame in frames:
            # Use the hardware simulator for extraction
            mfcc_frame = arm_mfcc_official_sim(frame)
            mfccs_list.append(mfcc_frame)

        final_mfccs = np.array(mfccs_list)

        # Ensure the output shape is strictly (32, 20)
        expected_frames = 32

        if final_mfccs.shape[0] < expected_frames:
            padding = np.zeros((expected_frames - final_mfccs.shape[0], N_MFCC))
            final_mfccs = np.vstack([final_mfccs, padding])
        elif final_mfccs.shape[0] > expected_frames:
            final_mfccs = final_mfccs[:expected_frames, :]

        return final_mfccs  # Shape: (n_frame, n_mfcc)

    except Exception as e:
        print(f"Error with MFCC,{e}")
        return None


def process_dataset(data_path):
    """
    Main processing loop: Iterates through folders, extracts features, and saves datasets.
    """
    # Load validation and test splits
    val_list = load_list(os.path.join(data_path, "validation_list.txt"))
    test_list = load_list(os.path.join(data_path, "testing_list.txt"))

    sets = {'train': {'X': [], 'Y': []}, 'val': {'X': [], 'Y': []}, 'test': {'X': [], 'Y': []}}

    # Define Label Map for Wake Word:
    # 0: marvin (Target), 1: unknown, 2: silence
    labels = TARGET_WORDS + ["unknown", "silence"]
    label2idx = {label: i for i, label in enumerate(labels)}
    all_folders = [f for f in os.listdir(data_path) if os.path.isdir(os.path.join(data_path, f))]

    random.seed(RANDOM_SEED)

    # --- Process Speech Samples ---
    for folder in tqdm(all_folders, desc="Processing folders"):
        if folder == "_background_noise_":
            continue

        print(f"Processing folder:{folder}")

        folder_path = os.path.join(data_path, folder)
        files = [f for f in os.listdir(folder_path) if f.endswith(".wav")]

        # Split files into sets based on lists
        temp_pools = {'train': [], 'val': [], 'test': []}
        for f in files:
            rel_path = os.path.normpath(os.path.join(folder, f))
            if rel_path in val_list:
                temp_pools['val'].append(rel_path)
            elif rel_path in test_list:
                temp_pools['test'].append(rel_path)
            else:
                temp_pools['train'].append(rel_path)

            # Define sample limits to balance the dataset
        sample_targets = {
            'train': min(len(temp_pools['train']), 100),
            'val': min(len(temp_pools['val']), 13),
            'test': min(len(temp_pools['test']), 13),
        }
        if folder in TARGET_WORDS:
            # Process Target Words (No limit)
            current_label_idx = label2idx[folder]
            for s in ['train', 'val', 'test']:
                for rel_p in temp_pools[s]:
                    abs_p = os.path.join(data_path, rel_p)
                    if s == 'train':
                        feat = extract_mfcc(abs_p, augment=True)
                    else:
                        feat = extract_mfcc(abs_p, augment=False)
                    if feat is not None:
                        sets[s]['X'].append(feat)
                        sets[s]['Y'].append(current_label_idx)
                print(f"TARGET KEYWORD: Add {len(temp_pools[s])} to {s} set;")
        else:
            # Process Unknown Words (Randomly sampled)
            current_label_idx = label2idx['unknown']
            for s in ['train', 'val', 'test']:
                selected = random.sample(temp_pools[s], sample_targets[s])
                for rel_p in selected:
                    abs_p = os.path.join(data_path, rel_p)
                    if s == 'train':
                        feat = extract_mfcc(abs_p, augment=True)
                    else:
                        feat = extract_mfcc(abs_p, augment=False)
                    if feat is not None:
                        sets[s]['X'].append(feat)
                        sets[s]['Y'].append(current_label_idx)
                print(f"Add {len(selected)} to {s} set;")

        # --- Process Silence Samples ---
    print("Generating Silence Sample...")
    noise_path = os.path.join(data_path, "_background_noise_")
    silence_count = 0
    for f in os.listdir(noise_path):
        if f.endswith(".wav"):
            try:
                y, sr = librosa.load(os.path.join(noise_path, f), sr=SAMPLE_RATE)
            except Exception as e:
                print(f"Error with loading noises, {e}")
                continue

            # Slice long noise files into 1-second segments
            for i in range(0, len(y) - SAMPLE_RATE, SAMPLE_RATE // 2):
                silence_count += 1
                y_segment = y[i:i + SAMPLE_RATE]

                # Ensure strict 16384 length for simulator
                if len(y_segment) < 16384:
                    y_segment = np.pad(y_segment, (0, 16384 - len(y_segment)))
                else:
                    y_segment = y_segment[:16384]

                # CRITICAL: Apply the SAME hardware simulation to silence!
                frames = librosa.util.frame(y_segment, frame_length=512, hop_length=512).T
                mfccs_for_one_second = []
                for frame in frames:
                    mfcc_frame = arm_mfcc_official_sim(frame)
                    mfccs_for_one_second.append(mfcc_frame)

                feat = np.array(mfccs_for_one_second)

                # Randomly assign to train/val/test
                r = np.random.rand()
                if r < 0.8:
                    s = 'train'
                elif r < 0.9:
                    s = 'val'
                else:
                    s = 'test'
                sets[s]['X'].append(feat)
                sets[s]['Y'].append(label2idx['silence'])
                if silence_count > 2000: break
    print(f"Silence generation done!"
          f"Add {silence_count} to set;")

    # --- Dataset Normalization (Z-Score) ---
    print("Normalizing Data...")
    X_train = np.array(sets['train']['X'])
    X_val = np.array(sets['val']['X'])
    X_test = np.array(sets['test']['X'])

    mean = np.mean(X_train)
    std = np.std(X_train)

    # Calculate global Mean and Std from the Training set
    # NOTE: These values must be copied to 'main.c' on the STM32!
    print(f"Dataset Mean: {mean}, Std: {std}")
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    # --- Save Processed Data ---
    print("Saving Data to files...")
    np.save(os.path.join(SAVE_PATH, "mean_std.npy"), [mean, std])
    np.save(os.path.join(SAVE_PATH, "X_train.npy"), X_train.astype('float32'))
    np.save(os.path.join(SAVE_PATH, "X_val.npy"), X_val.astype('float32'))
    np.save(os.path.join(SAVE_PATH, "X_test.npy"), X_test.astype('float32'))
    for s in ['train', 'val', 'test']:
        np.save(os.path.join(SAVE_PATH, f"Y_{s}.npy"), np.array(sets[s]['Y']).astype('int64'))
        print(f"{s} set: {len(sets[s]['Y'])} samples")


if __name__ == "__main__":
    process_dataset(DATASET_PATH)
