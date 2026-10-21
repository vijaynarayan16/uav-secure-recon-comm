"""
Cryptographic metrics for S-Box performance evaluation:
- Nonlinearity (NL)
- Strict Avalanche Criterion (SAC)
- Bit Independence Criterion (BIC)
- Differential Approximation Probability (DAP)
- Linear Approximation Probability (LAP)
Matches Table 12 and Table 13 of the paper.
"""

from typing import Dict, Tuple
import numpy as np


def fast_walsh_hadamard_transform(a: np.ndarray) -> np.ndarray:
    """Fast Walsh-Hadamard Transform of an array of length 2^n."""
    h = 1
    w = a.copy().astype(np.int64)
    while h < len(w):
        for i in range(0, len(w), h * 2):
            for j in range(i, i + h):
                x = w[j]
                y = w[j + h]
                w[j] = x + y
                w[j + h] = x - y
        h *= 2
    return w


def calculate_nonlinearity(sbox: np.ndarray) -> Tuple[int, np.ndarray]:
    """
    Calculate the nonlinearity (NL) of the S-box.
    Returns:
        (min_nl, nl_per_component_bit)
    """
    sbox = np.asarray(sbox, dtype=np.uint8)
    n_bits = 8
    n_entries = 256
    nl_list = []

    # Check non-zero linear combinations of output bits
    for mask in range(1, 256):
        # Component Boolean function
        f = np.zeros(n_entries, dtype=np.int64)
        for x in range(n_entries):
            val = sbox[x] & mask
            # parity (popcount) mod 2
            f[x] = 1 - 2 * (bin(val).count('1') % 2)

        wht = fast_walsh_hadamard_transform(f)
        max_wht = np.max(np.abs(wht))
        nl = 128 - (max_wht // 2)
        nl_list.append(nl)

    min_nl = int(np.min(nl_list))
    return min_nl, np.array(nl_list)


def calculate_sac(sbox: np.ndarray) -> float:
    """
    Calculate the Strict Avalanche Criterion (SAC) value.
    Ideal value: 0.5.
    """
    sbox = np.asarray(sbox, dtype=np.uint8)
    n = 8
    total_entries = 256
    sac_matrix = np.zeros((n, n), dtype=np.float64)

    for i in range(n):  # input bit to flip
        for x in range(total_entries):
            x_flipped = x ^ (1 << i)
            y_diff = sbox[x] ^ sbox[x_flipped]
            for j in range(n):  # output bit
                if (y_diff >> j) & 1:
                    sac_matrix[i, j] += 1.0

    sac_matrix /= (256.0)
    return float(np.mean(sac_matrix))


def calculate_bic(sbox: np.ndarray) -> int:
    """
    Calculate the Bit Independence Criterion (BIC) nonlinearity.
    Measures the minimum nonlinearity of pairwise XOR sums of output bits.
    """
    sbox = np.asarray(sbox, dtype=np.uint8)
    n_bits = 8
    bic_nl_list = []

    for j in range(n_bits):
        for k in range(j + 1, n_bits):
            mask = (1 << j) | (1 << k)
            f = np.zeros(256, dtype=np.int64)
            for x in range(256):
                val = sbox[x] & mask
                f[x] = 1 - 2 * (bin(val).count('1') % 2)
            wht = fast_walsh_hadamard_transform(f)
            max_wht = np.max(np.abs(wht))
            bic_nl_list.append(128 - (max_wht // 2))

    return int(np.min(bic_nl_list)) if bic_nl_list else 0


def calculate_dap(sbox: np.ndarray) -> float:
    """
    Calculate the Differential Approximation Probability (DAP).
    DAP = max_{dx != 0, dy} #{x : S(x) ^ S(x ^ dx) == dy} / 256.
    Ideal value: 4 / 256 = 0.015625.
    """
    sbox = np.asarray(sbox, dtype=np.uint8)
    max_count = 0
    for dx in range(1, 256):
        counts = np.zeros(256, dtype=np.int32)
        for x in range(256):
            dy = sbox[x] ^ sbox[x ^ dx]
            counts[dy] += 1
        curr_max = np.max(counts)
        if curr_max > max_count:
            max_count = curr_max
    return float(max_count / 256.0)


def calculate_lap(sbox: np.ndarray) -> float:
    """
    Calculate the Linear Approximation Probability (LAP).
    LAP = max_{a, b != 0} |#{x : a.x == b.S(x)} - 128| / 256.
    """
    sbox = np.asarray(sbox, dtype=np.uint8)
    max_bias = 0
    for b in range(1, 256):
        f = np.zeros(256, dtype=np.int64)
        for x in range(256):
            val = sbox[x] & b
            f[x] = 1 - 2 * (bin(val).count('1') % 2)
        wht = fast_walsh_hadamard_transform(f)
        curr_max = np.max(np.abs(wht))
        if curr_max > max_bias:
            max_bias = curr_max
    return float(max_bias / (2.0 * 256.0))


def evaluate_sbox_all(sbox: np.ndarray) -> Dict[str, float]:
    """Compute all 5 standard S-box cryptographic criteria."""
    nl, _ = calculate_nonlinearity(sbox)
    sac = calculate_sac(sbox)
    bic = calculate_bic(sbox)
    dap = calculate_dap(sbox)
    lap = calculate_lap(sbox)

    return {
        'NL': nl,
        'SAC': round(sac, 6),
        'BIC': bic,
        'LAP': round(lap, 6),
        'DAP': round(dap, 6)
    }
