# MicroMarvin 
> **A Bit-Exact, Hardware-Aware Offline Voice Assistant on STM32F4.**

MicroMarvin is a offline voice recognition system. It bridges the gap between high-level Python training and low-level C inference through **End-to-End DSP Bit-Exact Alignment**. 

Unlike typical demos, MicroMarvin ensures that the AI model "hears" the exact same features during inference as it did during training, achieving remarkable INT8 quantization accuracy.

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
![MCU](https://img.shields.io/badge/MCU-STM32F446RE-red.svg)
![AI](https://img.shields.io/badge/Framework-X--CUBE--AI-orange.svg)
![DSP](https://img.shields.io/badge/DSP-CMSIS--DSP-green.svg)

<video src="https://github.com/user-attachments/assets/2774a4e5-861c-4486-97da-d8788f8fca1a" style="max-width: 600px;">
</video>

---

## Key Engineering Highlights

### 1. Bit-Exact DSP Pipeline 
The most significant challenge in embedded AI is feature mismatch. MicroMarvin solves this via a custom-aligned MFCC pipeline:
*   **Custom CMSIS-DSP Implementation**: Modified the `arm_rfft_fast_f32` logic to match Python's signal processing quantity (aligned scaling and unpacking).
*   **Squared Energy for INT8**: Uses Magnitude Squared ($a^2+b^2$) to expand the dynamic range in the Log-domain, significantly reducing INT8 quantization errors.
*   **Dual-End Simulation**: A custom Python simulator replicates the hardware's packed FFT format and merging of DC/Nyquist frequencies, ensuring **0% feature drift**.
*   **Noise Floor Squashing**: Synchronized threshold logic ($0.0156$ / $512$ in int16) prevents the amplification of ambient noise by the `AbsMax` normalizer.

### 2. Full-Async Architecture 
Zero-blocking I/O design ensures the AI engine never starves for CPU cycles:
*   **Audio**: Non-stop 16kHz sampling via **I2S DMA** with double-buffering.
*   **Display**: **I2C DMA** for SSD1306 OLED (400kHz Fast Mode) using Horizontal Addressing. Full screen refresh takes **24.6ms** with **0% CPU load**.
*   **Sensors**: Interrupt-driven BME280 telemetry for environment monitoring.

---

##  Performance Metrics

Tested on **STM32F446RE @ 180MHz**.

### 1. Accuracy (Test Set)
| Task | Format | Accuracy |
| :--- | :--- | :--- |
| **Wake Word (Marvin)** | Float32 | 96.21% |
| **Wake Word (Marvin)** | **INT8** | **96.49%** |
| **Command KWS** | Float32 | 93.94% |
| **Command KWS** | **INT8** | **93.61%** |

![Confusion_matrix](Docs/confusion_matrix.png)

### 2. Inference & DSP Latency (Total Cycle Budget: 32ms)
| Operation | Latency (ms) | Frequency                 |
| :--- | :--- |:--------------------------|
| **MFCC Feature Extraction** | **0.4 ms** | Every 32ms                |
| **Wake Word Inference** | **5.0 ms** | Every 256ms               |
| **Command KWS Inference** | **18.7 ms** | When Active (Every 256ms) |
| **OLED Bus Occupancy** | **24.6 ms** | DMA (Background)          |

### 3. Resource Footprint
| Metric | Usage (Bytes) | Usage (KB) | Capacity % |
| :--- | :--- | :--- | :--- |
| **Flash** (Code + Weights) | 297,636 B | ~291 KB | 56.8% |
| **RAM** (Statics + Buffers) | 79,928 B | ~78 KB | 61.0% |

---
##  Model & DSP Architecture

### 1. The DSP Pipeline (Bit-Exact Engine)
To ensure high inference accuracy on the MCU, the data preprocessing pipeline is strictly aligned between Python and C.

*   **Windowing**: 512-sample Hanning window.
*   **Transform**: 512-point Real-FFT (RFFT).
*   **Spectral Processing**:
    *   **Unpacking**: The Packed RFFT output is unpacked to a full 257-bin spectrum.
    *   **Power Spectrum**: $|z|^2$ calculation to maximize dynamic range.
*   **Mel Filterbank**: 20 triangular filters, spanning 0Hz to 8000Hz.
*   **Feature Compression**: Type-2 Discrete Cosine Transform (DCT) to produce 20 MFCC coefficients per frame.
*   **Temporal Resolution**: 32 frames per second (32x20 input matrix).

### 2. Neural Network Architecture (DSCNN)
We utilize a **Depthwise Separable Convolutional Neural Network (DSCNN)**, which is specifically optimized for microcontrollers to reduce Multiply-Accumulate (MACC) operations and memory footprint.

| Layer Type | Filters/Units | Kernel | Stride | Activation |
| :--- | :--- | :--- | :--- | :--- |
| **Input** | (32, 20) | - | - | - |
| **Conv1D** | 32 / 128* | 3 / 5* | 1 | ReLU |
| **Batch Norm** | - | - | - | - |
| **SeparableConv1D**| 64 / 128* | 3 | 1 | ReLU |
| **GlobalAvgPooling**| - | - | - | - |
| **Dense** | 32 / 64* | - | - | ReLU |
| **Softmax** | 3 / 6 Classes | - | - | Softmax |

*\*Parameters differ between the Tiny Wake Word and the Command KWS models.*

**Why this architecture?**
- **Separable Convolutions**: Reduces parameters by ~70% compared to standard CNNs.
- **Global Average Pooling**: Replaces the memory-intensive `Flatten` layer, ensuring the model fits into the STM32's limited SRAM.
- ---
##  System Architecture

![Architecture](Docs/architecture.png)

---

##  Hardware Configuration

| Component | STM32 Pin | Interface |
| :--- | :--- | :--- |
| **INMP441 (MEMS Mic)** | PB10(CK), PB12(WS), PC3(SD) | I2S2 |
| **SSD1306 (OLED)** | PB8(SCL), PB9(SDA) | I2C1 (DMA) |
| **BME280 (Sensor)** | PB8 (SCL), PB9 (SDA) | I2C1 (IT) |
| **User Button (B1)** | PC13 | Trigger |

---

##  Directory Structure

*   `Firmware/`: STM32 Source code including customized CMSIS-DSP kernels and the non-blocking state machine.
*   `AI_Engine/`: **Bit-Exact Simulator**, training scripts, and TFLite conversion tools.
*   `Docs/`: Confusion matrices, hardware schematics, and performance logs.

---
## Dataset Preparation

This project uses the **Google Speech Commands Dataset (v2)** for training and validation. Due to its large size, the raw audio files are not included in this repository.

### 1. Download
Please download the dataset from one of the official sources:
*   [Google Speech Commands Dataset v0.02](https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz)

### 2. Structure
After downloading, extract the target keywords and organize the folders as follows:

```text
dataset/
└── raw/
    ├── _background_noise_/  # Required for silence/noise simulation
    ├── marvin/              # Positive samples
    ├── on/                  # Command samples
    ├── stop/                # Command samples
    ├── forward/             # Command samples
    ├── backward/            # Command samples
    ├── validation_list.txt  # Official split
    └── testing_list.txt     # Official split
```
*Note: All folders not listed in `TARGET_WORDS` (in `preprocess.py`) will automatically be treated as the **Unknown** class during preprocessing.*

##  Getting Started

### 1. Build Firmware
Import the `Firmware` folder into **STM32CubeIDE**. Compile and flash.


### 2. AI Pipeline
If you wish to retrain the models:
1. Navigate to `AI_Engine`.
2. Install dependencies: `pip install -r requirements.txt`.
3. Generate bit-exact features: `python preprocess_wake_word.py`.
4. Train: `python train_wake_word.py`.

---

##  License
This project is licensed under the **Apache License 2.0**.
Third-party libraries (STM32 HAL, CMSIS-DSP) are subject to their respective BSD/Apache licenses.

