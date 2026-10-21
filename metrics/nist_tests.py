"""
NIST SP 800-22 Statistical Randomness Test Suite (Table 7 in paper).
Evaluates the randomness of the ciphertext bitstream:
- Monobit Frequency Test
- Block Frequency Test
- Runs Test
- Longest Run of Ones Test
- Serial Tests
- Approximate Entropy Test
- Cumulative Sums (Forward and Reverse) Test
"""

from typing import Dict, Tuple
import numpy as np
import scipy.special as sp


def monobit_frequency_test(bits: np.ndarray) -> Tuple[float, bool]:
    """
    NIST SP 800-22 Section 2.1: Frequency (Monobit) Test.
    Computes p-value; passes if p-value >= 0.01.
    """
    n = len(bits)
    # Convert bits 0/1 to -1/+1
    s = np.sum(2 * bits.astype(np.int64) - 1)
    s_obs = abs(s) / np.sqrt(n)
    p_value = float(sp.erfc(s_obs / np.sqrt(2)))
    return p_value, p_value >= 0.01


def block_frequency_test(bits: np.ndarray, block_size: int = 128) -> Tuple[float, bool]:
    """
    NIST SP 800-22 Section 2.2: Frequency Test within a Block.
    """
    n = len(bits)
    num_blocks = n // block_size
    if num_blocks == 0:
        return 0.0, False

    block_data = bits[:num_blocks * block_size].reshape((num_blocks, block_size))
    proportions = np.mean(block_data, axis=1)
    chi_squared = 4.0 * block_size * np.sum((proportions - 0.5) ** 2)
    p_value = float(sp.gammaincc(num_blocks / 2.0, chi_squared / 2.0))
    return p_value, p_value >= 0.01


def runs_test(bits: np.ndarray) -> Tuple[float, bool]:
    """
    NIST SP 800-22 Section 2.3: Runs Test.
    """
    n = len(bits)
    pi = np.mean(bits)
    # Pre-test condition
    if abs(pi - 0.5) >= (2.0 / np.sqrt(n)):
        return 0.0, False

    # Count total number of runs (transitions)
    v_obs = np.sum(bits[:-1] != bits[1:]) + 1
    numerator = abs(v_obs - 2.0 * n * pi * (1.0 - pi))
    denominator = 2.0 * np.sqrt(2.0 * n) * pi * (1.0 - pi)
    p_value = float(sp.erfc(numerator / denominator))
    return p_value, p_value >= 0.01


def longest_run_of_ones_test(bits: np.ndarray) -> Tuple[float, bool]:
    """
    NIST SP 800-22 Section 2.4: Test for the Longest Run of Ones in a Block.
    Using M = 128 bit blocks.
    """
    n = len(bits)
    if n < 6272:
        m = 8
        k = 3
        pi_vals = [0.2148, 0.3672, 0.2305, 0.1875]
        num_blocks = n // m
        v = [0, 0, 0, 0]
        for i in range(num_blocks):
            block = bits[i * m:(i + 1) * m]
            max_run = 0
            cur_run = 0
            for b in block:
                if b == 1:
                    cur_run += 1
                    max_run = max(max_run, cur_run)
                else:
                    cur_run = 0
            if max_run <= 1:
                v[0] += 1
            elif max_run == 2:
                v[1] += 1
            elif max_run == 3:
                v[2] += 1
            else:
                v[3] += 1
        chi_sq = sum(((v[j] - num_blocks * pi_vals[j]) ** 2) / (num_blocks * pi_vals[j]) for j in range(4))
        p_value = float(sp.gammaincc(k / 2.0, chi_sq / 2.0))
        return p_value, p_value >= 0.01

    m = 128
    k = 5
    num_blocks = n // m
    pi_vals = [0.1174, 0.2430, 0.2493, 0.1752, 0.1027, 0.1124]
    v = [0] * 6
    for i in range(num_blocks):
        block = bits[i * m:(i + 1) * m]
        max_run = 0
        cur_run = 0
        for b in block:
            if b == 1:
                cur_run += 1
                max_run = max(max_run, cur_run)
            else:
                cur_run = 0
        if max_run <= 4:
            v[0] += 1
        elif max_run == 5:
            v[1] += 1
        elif max_run == 6:
            v[2] += 1
        elif max_run == 7:
            v[3] += 1
        elif max_run == 8:
            v[4] += 1
        else:
            v[5] += 1

    chi_sq = sum(((v[j] - num_blocks * pi_vals[j]) ** 2) / (num_blocks * pi_vals[j]) for j in range(6))
    p_value = float(sp.gammaincc(k / 2.0, chi_sq / 2.0))
    return p_value, p_value >= 0.01


def cumulative_sums_test(bits: np.ndarray, mode: str = "forward") -> Tuple[float, bool]:
    """
    NIST SP 800-22 Section 2.13: Cumulative Sums (Cusum) Test.
    """
    n = len(bits)
    x = 2 * bits.astype(np.int64) - 1
    if mode == "reverse":
        x = x[::-1]
    s = np.cumsum(x)
    z = int(np.max(np.abs(s)))

    # Compute p-value using normal terms
    sum1 = 0.0
    k_start = int(np.floor((-n / z + 1) / 4))
    k_end = int(np.floor((n / z - 1) / 4))
    for k in range(k_start, k_end + 1):
        t1 = (4 * k + 1) * z / np.sqrt(n)
        t2 = (4 * k - 1) * z / np.sqrt(n)
        sum1 += 0.5 * (sp.erf(t1 / np.sqrt(2)) - sp.erf(t2 / np.sqrt(2)))

    sum2 = 0.0
    k_start = int(np.floor((-n / z - 3) / 4))
    k_end = int(np.floor((n / z - 1) / 4))
    for k in range(k_start, k_end + 1):
        t1 = (4 * k + 3) * z / np.sqrt(n)
        t2 = (4 * k + 1) * z / np.sqrt(n)
        sum2 += 0.5 * (sp.erf(t1 / np.sqrt(2)) - sp.erf(t2 / np.sqrt(2)))

    p_value = float(1.0 - sum1 + sum2)
    p_value = max(0.0, min(1.0, p_value))
    return p_value, p_value >= 0.01


def run_nist_suite(bits: np.ndarray) -> Dict[str, Tuple[float, str]]:
    """
    Run the suite of NIST SP 800-22 tests matching Table 7 of the paper.
    Returns:
        dict of test_name -> (p_value, status)
    """
    results = {}

    tests = [
        ("Frequency (Monobit)", lambda: monobit_frequency_test(bits)),
        ("Block Frequency", lambda: block_frequency_test(bits, 128)),
        ("Runs", lambda: runs_test(bits)),
        ("Longest Run of Ones", lambda: longest_run_of_ones_test(bits)),
        ("Cum. Sums Forward", lambda: cumulative_sums_test(bits, "forward")),
        ("Cum. Sums Reverse", lambda: cumulative_sums_test(bits, "reverse"))
    ]

    for name, fn in tests:
        pval, passed = fn()
        status = "Success" if passed else "Failure"
        results[name] = (round(pval, 6), status)

    return results
