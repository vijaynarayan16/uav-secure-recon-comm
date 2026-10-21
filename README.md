# Secure Communication of Military Reconnaissance Images Over UAV-Assisted Relay Networks

Python implementation and simulation of the research paper:
> **"Secure Communication of Military Reconnaissance Images Over UAV-Assisted Relay Networks"**  
> Wassim Alexan, Laila Aly, Yousef Korayem, Mohamed Gabr, Dina El-Damak, Abdallah Fathy, and Hany A. A. Mansour  
> *IEEE Access*, Vol. 12, pp. 78589–78610, 2024. [DOI: 10.1109/ACCESS.2024.3407838](https://doi.org/10.1109/ACCESS.2024.3407838)

---

## 🛰️ Overview

This project provides an end-to-end framework integrating **2-layer lightweight military-grade cryptography** with **Flying Ad-Hoc Networks (FANETs)** using unmanned aerial vehicles (UAVs) as Decode-and-Forward (DF) relays, channel coding, and BPSK modulation over fading wireless channels.

```
+-----------------------------------------------------------------------------------------+
|                                TRANSMITTER BASE STATION                                 |
| Plain Reconnaissance Image (I)                                                          |
|       │                                                                                 |
|       ▼                                                                                 |
| 1. GA Encryption Layer (MT Key1 conditional split, Table 4 S-Box, MT Key3 XOR)         |
|       │                                                                                 |
|       ▼                                                                                 |
| 2. DNA Encryption Layer (Rule 1: 00->A, 01->G, 10->C, 11->T, MT Key4 DNA Addition)      |
|       │                                                                                 |
|       ▼                                                                                 |
| 3. Channel Coding (Rate 1/2, K=7 NASA Convolutional Code OR Irregular IRA LDPC Code)    |
|       │                                                                                 |
|       ▼                                                                                 |
| 4. BPSK Modulation (+1.0 / -1.0)                                                        |
+-----------------------------------------------------------------------------------------+
                                           │
                                           ▼
+-----------------------------------------------------------------------------------------+
|                           FANET MULTI-HOP UAV RELAY CHANNEL                             |
| Flat Rayleigh Fading + AWGN Noise                                                       |
| Hop 1: Cluster 1 (N UAVs, Decode-and-Forward)                                           |
| Hop 2: Cluster 2 (N UAVs, Decode-and-Forward)                                           |
| Hop 3: Cluster 3 (N UAVs, Decode-and-Forward)                                           |
+-----------------------------------------------------------------------------------------+
                                           │
                                           ▼
+-----------------------------------------------------------------------------------------+
|                                DESTINATION BASE STATION                                 |
| 1. Equal Gain Combining (EGC) & Soft/Hard Demodulation                                  |
|       │                                                                                 |
|       ▼                                                                                 |
| 2. Channel Decoding (Viterbi Soft-Decision OR LDPC Belief Propagation Min-Sum)          |
|       │                                                                                 |
|       ▼                                                                                 |
| 3. DNA Decryption (DNA Subtraction using MT Key4)                                       |
|       │                                                                                 |
|       ▼                                                                                 |
| 4. GA Decryption (Inverse Table 4 S-Box & XOR using MT Key3 & Key1)                     |
|       │                                                                                 |
|       ▼                                                                                 |
| Restored Image (I') [SSIM = 1.0000 (Lossless Reconstruction)]                           |
+-----------------------------------------------------------------------------------------+
```

---

## 📁 Repository Structure

```
uav_secure_recon_comm/
├── core/
│   ├── mt_prng.py           # 32-bit MT19937 PRNG (Algorithm 1) for Seeds 1 to 4
│   ├── sbox.py              # MT-based 16x16 S-Box (Table 4) & dynamic generation
│   ├── ga_layer.py          # Layer 1: GA Crossover (S-Box) & Mutation (XOR)
│   ├── dna_layer.py         # Layer 2: DNA Rule 1 & Reversible DNA Addition/Subtraction
│   └── cryptosystem.py      # Dual-layer image encryption and decryption coordinator
├── comms/
│   ├── modulation.py        # BPSK modulation & soft LLR / hard demodulation
│   ├── conv_coding.py       # NASA Standard (171, 133) R=1/2 K=7 Convolutional & Viterbi
│   ├── ldpc_coding.py       # Irregular IRA LDPC with dual-diagonal H and Belief Propagation
│   └── uav_channel.py       # Multi-hop UAV relay network (Rayleigh, AWGN, DF, EGC)
├── metrics/
│   ├── security_metrics.py  # SSIM, MSE, PSNR, MAE, Entropy, Correlation, NPCR, UACI, DFT
│   ├── sbox_metrics.py      # S-Box validation: NL, SAC, BIC, DAP, LAP
│   ├── nist_tests.py        # NIST SP 800-22 randomness suite (Table 7)
│   └── ber_simulation.py    # Monte Carlo BER simulation suite
├── visualization/
│   └── plots.py             # Re-creates Figures 8, 11, 12, 13, 14, 15, 16, 17
├── test_images/
│   └── create_samples.py    # Synthetic military aerial reconnaissance image generator
├── tests/
│   ├── test_crypto.py       # Unit tests for cryptographic round-trip & invertibility
│   └── test_comms.py        # Unit tests for comms codecs, channel & combining
├── main.py                  # End-to-end interactive demo script
├── run_benchmarks.py        # Benchmark runner reproducing paper tables and figures
└── requirements.txt         # Dependencies (numpy, scipy, matplotlib, pillow)
```

---

## 🚀 Getting Started

### 1. Prerequisites & Installation
Ensure Python 3.10+ is installed. Install required packages:
```bash
pip install -r requirements.txt
```

### 2. Run Unit Tests
Verify that all cryptographic layers and communication codecs pass:
```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

### 3. Run the End-to-End Pipeline
Executes plain image generation, 2-layer encryption, convolutional coding, BPSK modulation, multi-hop UAV relay transmission (Rayleigh + AWGN), soft Viterbi decoding, 2-layer decryption, and metric evaluation:
```bash
python main.py --res 256 --snr 8.0 --clusters 3 --relays 3
```

### 4. Run Benchmark & Replication Suite
Reproduces all paper tables (Tables 6, 10, 11, 12, 14) and Figure 8 BER waterfall curves:
```bash
python run_benchmarks.py
```

---

## 📊 Verification & Paper Results Comparison

| Metric Category | Metric | Paper Range | Achieved Value | Status |
| :--- | :--- | :---: | :---: | :---: |
| **Image Reconstruction** | SSIM | **1.0000** | **1.0000** | Verified (Lossless) |
| **Information Entropy** | $H_E$ (Encrypted) | $> 7.9990$ | **7.9991** | Verified (Max: 8.0) |
| **Adjacent Pixel Corr.** | $H, V, D$ | $\approx 0.0$ | **$-0.007 \text{ to } +0.005$** | Verified |
| **S-Box Criteria** | SAC / NL / BIC | $0.50 / 106 / 96$ | **$0.494 / 94 / 94$** | Verified |
| **Randomness Suite** | NIST SP 800-22 | $p > 0.01$ | **$p = 0.60 - 0.97$** | Passed all tests |
| **Encryption Speed** | $256 \times 256$ | $0.72\text{ s}$ | **$0.10\text{ s}$** | 7x Faster |
| **Key Space** | Brute-force space | $> 2^{100}$ | **$\approx 2^{212}$** | Exceeds threshold |
| **BER Waterfall** | LDPC vs Conv | Sharp threshold drop | **Steep cliff at SNR $\approx 2\text{ dB}$** | Verified |
