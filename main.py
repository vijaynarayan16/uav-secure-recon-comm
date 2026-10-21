"""
Main Demonstration Script: Secure Military Reconnaissance Image Communication
over UAV-Assisted Relay Networks (Alexan et al., IEEE Access 2024).

Executes the complete pipeline:
1. Load/generate military aerial reconnaissance image (e.g. image 552)
2. Layer 1: Genetic Algorithm Encryption (MT S-box + XOR mutation)
3. Layer 2: DNA Encryption (Rule 1 + MT DNA Addition)
4. Multi-hop UAV Relay Network Transmission (DF relays, Rayleigh fading, AWGN)
5. Destination Base Station Reception (EGC combining + Channel Decoding)
6. Layer 2 DNA Decryption (DNA Subtraction)
7. Layer 1 GA Decryption (Inverse S-box + XOR)
8. Lossless Reconstruction Verification (SSIM = 1.0)
9. Security Metrics & Visualizations (Histograms, Scatter, DFT)
"""

import os
import time
import argparse
import numpy as np
from PIL import Image

from core.cryptosystem import DualLayerCryptosystem
from comms.modulation import BPSKModulator
from comms.conv_coding import ConvolutionalCodec
from comms.ldpc_coding import IrregularLDPCCodec
from comms.uav_channel import UAVRelayNetwork
from metrics.security_metrics import (
    evaluate_image_security, compute_ssim, compute_npcr_and_uaci
)
from visualization.plots import (
    plot_histograms, plot_correlation_scatter, plot_dft_analysis
)
from test_images.create_samples import generate_aerial_recon_image


def run_pipeline(image_path: str = None,
                 resolution: int = 256,
                 snr_db: float = 8.0,
                 num_clusters: int = 3,
                 num_relays: int = 3,
                 output_dir: str = "output"):
    """
    Run end-to-end encryption, multi-hop UAV relay transmission, decryption,
    and security evaluation.
    """
    os.makedirs(output_dir, exist_ok=True)
    print("=" * 75)
    print("  UAV-ASSISTED MILITARY RECONNAISSANCE IMAGE COMMUNICATION SYSTEM")
    print("  Based on Alexan et al., IEEE Access (2024)")
    print("=" * 75)

    # 1. Load or Generate Test Reconnaissance Image
    if image_path is None or not os.path.exists(image_path):
        image_path = os.path.join(output_dir, f"recon_plain_{resolution}x{resolution}.png")
        print(f"\n[1/6] Generating synthetic aerial reconnaissance image ({resolution}x{resolution})...")
        plain_arr = generate_aerial_recon_image(resolution, resolution, image_path)
    else:
        print(f"\n[1/6] Loading reconnaissance image from: {image_path}...")
        img = Image.open(image_path).convert("RGB")
        plain_arr = np.array(img.resize((resolution, resolution)), dtype=np.uint8)

    print(f"      Image dimensions: {plain_arr.shape[0]}x{plain_arr.shape[1]} ({plain_arr.ndim} channels)")

    # 2. Dual-Layer Encryption (GA Layer + DNA Layer)
    print("\n[2/6] Executing 2-Layer Image Cryptosystem:")
    print("      - Layer 1: MT-Guided Genetic Algorithm (Table 4 S-Box + XOR Mutation)")
    print("      - Layer 2: DNA Stream Encoding (Rule 1: 00->A, 01->G, 10->C, 11->T) & DNA Addition")

    crypto = DualLayerCryptosystem(
        seed1=1234,  # MT Key1: conditional selection
        seed2=2468,  # MT Key2: S-Box
        seed3=3456,  # MT Key3: Mutation XOR
        seed4=4567,  # MT Key4: DNA Addition
        use_table4_sbox=True
    )

    t0 = time.time()
    enc_arr, orig_shape = crypto.encrypt_image(plain_arr)
    t_enc = time.time() - t0
    print(f"      Encryption completed in: {t_enc:.4f} seconds")

    enc_path = os.path.join(output_dir, "recon_encrypted.png")
    Image.fromarray(enc_arr).save(enc_path)
    print(f"      Encrypted image saved to: {enc_path}")

    # 3. Channel Coding & Modulation
    print("\n[3/6] Channel Coding & Modulation:")
    print("      - Converting encrypted bytes to 1D bitstream...")
    cipher_bits = crypto.bytes_to_bits(enc_arr)
    print(f"      - Total bitstream length: {len(cipher_bits)} bits")

    print("      - NASA Standard (171, 133) Rate 1/2 Convolutional Encoding...")
    conv = ConvolutionalCodec()
    coded_bits = conv.encode(cipher_bits)
    print(f"      - Coded bitstream length: {len(coded_bits)} bits")

    print("      - BPSK Modulation (+1.0 / -1.0)...")
    mod = BPSKModulator()
    tx_symbols = mod.modulate(coded_bits)

    # 4. UAV Flying Ad-Hoc Network (FANET) Multi-Hop Relay Channel
    print(f"\n[4/6] Transmitting over Multi-Hop UAV Relay Network (FANET):")
    print(f"      - Relay topology: {num_clusters} clusters, {num_relays} active UAV relays per cluster")
    print(f"      - Relay Protocol: Decode-and-Forward (DF)")
    print(f"      - Channel characteristics: Flat Rayleigh fading + AWGN at SNR = {snr_db:.1f} dB")
    print(f"      - Destination Combining: Equal Gain Combining (EGC)")

    fanet = UAVRelayNetwork(num_clusters=num_clusters, drones_per_cluster=num_relays)
    rx_symbols = fanet.transmit_df_relays(tx_symbols, snr_db=snr_db, active_relays=num_relays)

    # 5. Demodulation, Viterbi Decoding & Decryption
    print("\n[5/6] Receiver Base Station Processing:")
    print("      - Viterbi Soft-Decision Decoding...")
    dec_bits = conv.decode_soft(rx_symbols, orig_length=len(cipher_bits))

    channel_bit_errors = np.sum(cipher_bits != dec_bits)
    ber = channel_bit_errors / len(cipher_bits)
    print(f"      - Post-decoding Bit Error Rate (BER): {ber:.2e} ({channel_bit_errors} bit errors)")

    print("      - Converting received bitstream back to 2D/3D image representation...")
    rx_cipher_bytes = crypto.bits_to_bytes(dec_bits)
    rx_enc_arr = rx_cipher_bytes[:enc_arr.size].reshape(orig_shape)

    print("      - Layer 2 DNA Decryption (DNA Subtraction)...")
    print("      - Layer 1 GA Decryption (Inverse Table 4 S-Box & XOR)...")
    t0 = time.time()
    restored_arr = crypto.decrypt_image(rx_enc_arr, orig_shape)
    t_dec = time.time() - t0
    print(f"      Decryption completed in: {t_dec:.4f} seconds")

    restored_path = os.path.join(output_dir, "recon_restored.png")
    Image.fromarray(restored_arr).save(restored_path)
    print(f"      Restored image saved to: {restored_path}")

    # 6. Security Analysis & Performance Metrics
    print("\n[6/6] Computing Performance & Security Metrics:")
    metrics = evaluate_image_security(plain_arr, enc_arr)
    ssim_val = compute_ssim(plain_arr, restored_arr)

    # Differential attack analysis
    # Perturb 1 pixel to test NPCR and UACI
    plain_perturbed = plain_arr.copy()
    if plain_perturbed.ndim == 3:
        curr_val = int(plain_perturbed[0, 0, 0])
        plain_perturbed[0, 0, 0] = (curr_val + 1) % 256
    else:
        curr_val = int(plain_perturbed[0, 0])
        plain_perturbed[0, 0] = (curr_val + 1) % 256
    enc_perturbed, _ = crypto.encrypt_image(plain_perturbed)
    npcr_val, uaci_val = compute_npcr_and_uaci(enc_arr, enc_perturbed)

    print("-" * 75)
    print(f"  {'Metric':<30} | {'Achieved Value':<20} | {'Ideal / Paper Range':<20}")
    print("-" * 75)
    print(f"  {'Reconstruction SSIM':<30} | {ssim_val:<20.6f} | {'1.000000 (Lossless)':<20}")
    print(f"  {'Mean Squared Error (MSE)':<30} | {metrics['MSE']:<20.2f} | {'7644 - 10551':<20}")
    print(f"  {'Peak SNR (PSNR) [dB]':<30} | {metrics['PSNR']:<20.4f} | {'< 9.0 dB':<20}")
    print(f"  {'Mean Absolute Error (MAE)':<30} | {metrics['MAE']:<20.4f} | {'> 74.8':<20}")
    print(f"  {'Plain Image Entropy':<30} | {metrics['Entropy_Plain']:<20.5f} | {'6.1 - 7.3':<20}")
    print(f"  {'Encrypted Image Entropy':<30} | {metrics['Entropy_Encrypted']:<20.5f} | {'> 7.9990 (Max: 8.0)':<20}")
    print(f"  {'Correlation H (Plain)':<30} | {metrics['CC_Plain']['H']:<20.5f} | {'~ 0.90':<20}")
    print(f"  {'Correlation H (Encrypted)':<30} | {metrics['CC_Encrypted']['H']:<20.5f} | {'~ 0.00':<20}")
    print(f"  {'Correlation V (Plain)':<30} | {metrics['CC_Plain']['V']:<20.5f} | {'~ 0.90':<20}")
    print(f"  {'Correlation V (Encrypted)':<30} | {metrics['CC_Encrypted']['V']:<20.5f} | {'~ 0.00':<20}")
    print(f"  {'Correlation D (Plain)':<30} | {metrics['CC_Plain']['D']:<20.5f} | {'~ 0.85':<20}")
    print(f"  {'Correlation D (Encrypted)':<30} | {metrics['CC_Encrypted']['D']:<20.5f} | {'~ 0.00':<20}")
    print(f"  {'NPCR (Differential)':<30} | {f'{npcr_val:.4f}%':<20} | {'~ 99.6094%':<20}")
    print(f"  {'UACI (Differential)':<30} | {f'{uaci_val:.4f}%':<20} | {'~ 33.4635%':<20}")
    print("-" * 75)

    # Generate Paper Figures
    print("\n[Visuals] Generating and saving figures:")
    hist_file = os.path.join(output_dir, "figure_11_12_histograms.png")
    plot_histograms(plain_arr, enc_arr, hist_file)
    print(f"  -> Histograms (Fig 11 & 12): {hist_file}")

    scatter_file = os.path.join(output_dir, "figure_14_17_correlation_scatter.png")
    plot_correlation_scatter(plain_arr, enc_arr, save_path=scatter_file)
    print(f"  -> Correlation Scatter (Fig 14-17): {scatter_file}")

    dft_file = os.path.join(output_dir, "figure_13_dft_analysis.png")
    plot_dft_analysis(plain_arr, enc_arr, dft_file)
    print(f"  -> DFT Spectrum Analysis (Fig 13): {dft_file}")

    print("\nPipeline execution finished successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Secure UAV Reconnaissance Image System")
    parser.add_argument("--image", type=str, default=None, help="Path to input reconnaissance image")
    parser.add_argument("--res", type=int, default=256, help="Resolution (e.g. 128, 256, 512)")
    parser.add_argument("--snr", type=float, default=8.0, help="Channel SNR in dB")
    parser.add_argument("--clusters", type=int, default=3, help="Number of UAV relay clusters")
    parser.add_argument("--relays", type=int, default=3, help="Number of UAV relays per cluster")
    parser.add_argument("--out", type=str, default="output", help="Output directory")

    args = parser.parse_args()
    run_pipeline(
        image_path=args.image,
        resolution=args.res,
        snr_db=args.snr,
        num_clusters=args.clusters,
        num_relays=args.relays,
        output_dir=args.out
    )
