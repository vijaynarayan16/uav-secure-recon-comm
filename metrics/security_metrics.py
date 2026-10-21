"""
Image Security and Quality Evaluation Metrics.
Implements the formulas from Table 5 of the paper:
- SSIM (Eq 4-5)
- MSE (Eq 6)
- PSNR (Eq 7)
- MAE (Eq 8)
- Information Entropy (Eq 9)
- 2D DFT (Eq 10)
- Correlation Coefficients in Horizontal, Vertical, and Diagonal directions (Eq 11-14)
- NPCR and UACI differential cryptanalysis (Eq 15-17)
"""

from typing import Dict, Tuple, List
import numpy as np


def compute_mse(img1: np.ndarray, img2: np.ndarray) -> float:
    """Mean Squared Error (Eq 6)."""
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    return float(np.mean((img1 - img2) ** 2))


def compute_psnr(img1: np.ndarray, img2: np.ndarray, max_val: float = 255.0) -> float:
    """Peak Signal-to-Noise Ratio (Eq 7) in dB."""
    mse = compute_mse(img1, img2)
    if mse == 0:
        return float('inf')
    return float(10.0 * np.log10((max_val ** 2) / mse))


def compute_mae(img1: np.ndarray, img2: np.ndarray) -> float:
    """Mean Absolute Error (Eq 8)."""
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    return float(np.mean(np.abs(img1 - img2)))


def compute_entropy(img: np.ndarray) -> float:
    """
    Shannon Information Entropy (Eq 9).
    Theoretical optimum for 8-bit image: 8.0 bits.
    """
    flat = img.flatten().astype(np.uint8)
    counts = np.bincount(flat, minlength=256)
    probs = counts / float(len(flat))
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def compute_ssim(img1: np.ndarray, img2: np.ndarray, k1: float = 0.01, k2: float = 0.03, l: float = 255.0) -> float:
    """
    Structural Similarity Index Measure (Eq 4-5).
    Ideal value: 1.0 (for identical reconstructed images).
    """
    x = img1.astype(np.float64).flatten()
    y = img2.astype(np.float64).flatten()

    c1 = (k1 * l) ** 2
    c2 = (k2 * l) ** 2

    mu_x = np.mean(x)
    mu_y = np.mean(y)

    var_x = np.var(x)
    var_y = np.var(y)
    cov_xy = np.cov(x, y, bias=True)[0, 1]

    numerator = (2.0 * mu_x * mu_y + c1) * (2.0 * cov_xy + c2)
    denominator = (mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2)

    return float(numerator / denominator)


def compute_correlation_coefficients(img: np.ndarray, num_samples: int = 5000, seed: int = 42) -> Dict[str, float]:
    """
    Compute adjacent pixel correlation coefficients (Eq 11-14) in:
    - Horizontal direction (H)
    - Vertical direction (V)
    - Diagonal direction (D)
    """
    # If RGB, compute across all pixels or convert to 2D
    if img.ndim == 3:
        img_gray = (0.2989 * img[:, :, 0] + 0.5870 * img[:, :, 1] + 0.1140 * img[:, :, 2]).astype(np.float64)
    else:
        img_gray = img.astype(np.float64)

    h, w = img_gray.shape
    rng = np.random.default_rng(seed)

    # Random coordinate sampling
    num_samples = min(num_samples, (h - 1) * (w - 1))
    rows = rng.integers(0, h - 1, size=num_samples)
    cols = rng.integers(0, w - 1, size=num_samples)

    # Pixel pairs
    x_h = img_gray[rows, cols]
    y_h = img_gray[rows, cols + 1]

    x_v = img_gray[rows, cols]
    y_v = img_gray[rows + 1, cols]

    x_d = img_gray[rows, cols]
    y_d = img_gray[rows + 1, cols + 1]

    def _corr(a, b):
        cov = np.cov(a, b)
        var_a = cov[0, 0]
        var_b = cov[1, 1]
        if var_a == 0 or var_b == 0:
            return 0.0
        return float(cov[0, 1] / np.sqrt(var_a * var_b))

    return {
        'H': round(_corr(x_h, y_h), 6),
        'V': round(_corr(x_v, y_v), 6),
        'D': round(_corr(x_d, y_d), 6)
    }


def compute_npcr_and_uaci(img1: np.ndarray, img2: np.ndarray) -> Tuple[float, float]:
    """
    Number of Pixels Change Rate (NPCR, Eq 15-16) and
    Unified Average Changing Intensity (UACI, Eq 17).
    Ideal NPCR: ~99.6094%. Ideal UACI: ~33.4635%.
    """
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)

    diff = img1 != img2
    npcr = float(np.sum(diff) / img1.size * 100.0)

    uaci = float(np.sum(np.abs(img1 - img2) / 255.0) / img1.size * 100.0)

    return round(npcr, 4), round(uaci, 4)


def compute_dft_spectrum(img: np.ndarray) -> np.ndarray:
    """
    2D Discrete Fourier Transform spectrum magnitude (Eq 10).
    """
    if img.ndim == 3:
        gray = 0.2989 * img[:, :, 0] + 0.5870 * img[:, :, 1] + 0.1140 * img[:, :, 2]
    else:
        gray = img.astype(np.float64)

    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1.0)
    return magnitude_spectrum


def evaluate_image_security(plain_img: np.ndarray, enc_img: np.ndarray) -> Dict[str, any]:
    """Evaluate full suite of security metrics between plain and encrypted images."""
    mse = compute_mse(plain_img, enc_img)
    psnr = compute_psnr(plain_img, enc_img)
    mae = compute_mae(plain_img, enc_img)
    h_plain = compute_entropy(plain_img)
    h_enc = compute_entropy(enc_img)
    cc_plain = compute_correlation_coefficients(plain_img)
    cc_enc = compute_correlation_coefficients(enc_img)

    return {
        'MSE': round(mse, 2),
        'PSNR': round(psnr, 4),
        'MAE': round(mae, 4),
        'Entropy_Plain': round(h_plain, 5),
        'Entropy_Encrypted': round(h_enc, 5),
        'CC_Plain': cc_plain,
        'CC_Encrypted': cc_enc
    }
