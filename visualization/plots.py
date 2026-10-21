"""
Visualization module reproducing figures from the paper:
- Figure 11 & 12: Histograms of plain and encrypted images
- Figure 14 - 17: Adjacent pixel correlation scatter diagrams
- Figure 13: 2D Discrete Fourier Transform (DFT) spectrum
- Figure 8: Bit Error Rate (BER) versus SNR curves for UAV FANET scenarios
"""

import os
from typing import Dict, Optional
import numpy as np
import matplotlib.pyplot as plt
from metrics.security_metrics import compute_dft_spectrum


def plot_histograms(plain_img: np.ndarray, enc_img: np.ndarray, save_path: str = "histograms.png"):
    """
    Plot and save RGB/Grayscale histograms comparing plain vs encrypted images
    (reproducing Figure 11 and Figure 12).
    """
    fig, axes = plt.subplots(2, 3 if plain_img.ndim == 3 else 1, figsize=(12, 6))
    if plain_img.ndim == 2:
        axes = np.expand_dims(axes, axis=1)

    colors = ('red', 'green', 'blue') if plain_img.ndim == 3 else ('black',)

    for c_idx, color in enumerate(colors):
        p_ch = plain_img[:, :, c_idx] if plain_img.ndim == 3 else plain_img
        e_ch = enc_img[:, :, c_idx] if enc_img.ndim == 3 else enc_img

        # Plain histogram
        axes[0, c_idx].hist(p_ch.flatten(), bins=256, range=[0, 256], color=color, alpha=0.7)
        axes[0, c_idx].set_title(f"Plain Image - {color.capitalize()} Channel" if plain_img.ndim == 3 else "Plain Image Histogram")
        axes[0, c_idx].set_xlim([0, 255])
        axes[0, c_idx].grid(True, linestyle='--', alpha=0.5)

        # Encrypted histogram
        axes[1, c_idx].hist(e_ch.flatten(), bins=256, range=[0, 256], color=color, alpha=0.7)
        axes[1, c_idx].set_title(f"Encrypted Image - {color.capitalize()} Channel" if plain_img.ndim == 3 else "Encrypted Image Histogram")
        axes[1, c_idx].set_xlim([0, 255])
        axes[1, c_idx].grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
    return save_path


def plot_correlation_scatter(plain_img: np.ndarray, enc_img: np.ndarray,
                             num_samples: int = 3000, save_path: str = "correlation_scatter.png"):
    """
    Plot adjacent pixel correlation scatter diagrams in H, V, D directions
    (reproducing Figure 14 - Figure 17).
    """
    if plain_img.ndim == 3:
        p_gray = (0.2989 * plain_img[:, :, 0] + 0.5870 * plain_img[:, :, 1] + 0.1140 * plain_img[:, :, 2]).astype(np.uint8)
        e_gray = (0.2989 * enc_img[:, :, 0] + 0.5870 * enc_img[:, :, 1] + 0.1140 * enc_img[:, :, 2]).astype(np.uint8)
    else:
        p_gray = plain_img
        e_gray = enc_img

    h, w = p_gray.shape
    rng = np.random.default_rng(42)
    rows = rng.integers(0, h - 1, size=num_samples)
    cols = rng.integers(0, w - 1, size=num_samples)

    # Pairs
    p_h_x, p_h_y = p_gray[rows, cols], p_gray[rows, cols + 1]
    p_v_x, p_v_y = p_gray[rows, cols], p_gray[rows + 1, cols]
    p_d_x, p_d_y = p_gray[rows, cols], p_gray[rows + 1, cols + 1]

    e_h_x, e_h_y = e_gray[rows, cols], e_gray[rows, cols + 1]
    e_v_x, e_v_y = e_gray[rows, cols], e_gray[rows + 1, cols]
    e_d_x, e_d_y = e_gray[rows, cols], e_gray[rows + 1, cols + 1]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    # Plain row
    axes[0, 0].scatter(p_h_x, p_h_y, s=1, c='#d9822b', alpha=0.4)
    axes[0, 0].set_title("(a) Horizontal, plain")
    axes[0, 1].scatter(p_v_x, p_v_y, s=1, c='#d9822b', alpha=0.4)
    axes[0, 1].set_title("(b) Vertical, plain")
    axes[0, 2].scatter(p_d_x, p_d_y, s=1, c='#d9822b', alpha=0.4)
    axes[0, 2].set_title("(c) Diagonal, plain")

    # Encrypted row
    axes[1, 0].scatter(e_h_x, e_h_y, s=1, c='#d9822b', alpha=0.4)
    axes[1, 0].set_title("(d) Horizontal, encrypted")
    axes[1, 1].scatter(e_v_x, e_v_y, s=1, c='#d9822b', alpha=0.4)
    axes[1, 1].set_title("(e) Vertical, encrypted")
    axes[1, 2].scatter(e_d_x, e_d_y, s=1, c='#d9822b', alpha=0.4)
    axes[1, 2].set_title("(f) Diagonal, encrypted")

    for ax in axes.flat:
        ax.set_xlim([0, 255])
        ax.set_ylim([0, 255])
        ax.set_aspect('equal')
        ax.grid(True, linestyle=':', alpha=0.4)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
    return save_path


def plot_dft_analysis(plain_img: np.ndarray, enc_img: np.ndarray, save_path: str = "dft_analysis.png"):
    """
    Plot 2D Discrete Fourier Transform spectrum comparison (reproducing Figure 13).
    """
    dft_plain = compute_dft_spectrum(plain_img)
    dft_enc = compute_dft_spectrum(enc_img)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(dft_plain, cmap='gray')
    axes[0].set_title("(a) Plain image DFT (Edges & structures visible)")
    axes[0].axis('off')

    axes[1].imshow(dft_enc, cmap='gray')
    axes[1].set_title("(b) Encrypted image DFT (Homogeneous white noise)")
    axes[1].axis('off')

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
    return save_path


def plot_ber_curves(results: Dict[str, Dict[str, np.ndarray]], save_path: str = "ber_curves.png"):
    """
    Plot BER vs SNR waterfall curves matching Figure 8 (a, b, c).
    results: Dictionary containing simulation data for scenarios:
        'Scenario_A' (RGs=1, N=3)
        'Scenario_B' (RGs=2, N=6)
        'Scenario_C' (RGs=3, N=9)
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    scenario_labels = [
        ('Scenario_A', '(a) UAV RGs = 1, N = 3', axes[0]),
        ('Scenario_B', '(b) UAV RGs = 2, N = 6', axes[1]),
        ('Scenario_C', '(c) UAV RGs = 3, N = 9', axes[2])
    ]

    styles = {
        'LOS only': ('black', '-o'),
        '1 relay': ('red', '-s'),
        '2 relays': ('red', '-s'),
        '3 relays': ('red', '-s'),
        '4 relays': ('blue', '-^'),
        '6 relays': ('blue', '-^'),
        '9 relays': ('green', '-d'),
        'LDPC': ('gold', '-v')
    }

    for key, title, ax in scenario_labels:
        data = results.get(key, {})
        snr_vals = data.get('snr_db', np.arange(0, 7, 1))

        for curve_name, ber_vals in data.items():
            if curve_name == 'snr_db':
                continue
            color, marker = styles.get(curve_name, ('gray', '-x'))
            # Clip BER below 10^-7 for visual representation matching paper
            ber_clipped = np.clip(ber_vals, 1e-7, 1.0)
            ax.semilogy(snr_vals, ber_clipped, marker, color=color, label=curve_name, linewidth=1.8, markersize=5)

        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel('SNR [dB]', fontsize=11)
        ax.set_ylabel('BER', fontsize=11)
        ax.set_xlim([0, 6])
        ax.set_ylim([1e-7, 1e-1])
        ax.grid(True, which='both', linestyle='--', alpha=0.5)
        ax.legend(loc='upper right', fontsize=9)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
    return save_path
