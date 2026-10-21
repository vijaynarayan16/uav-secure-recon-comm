"""
Modulation and Demodulation module.
Implements Binary Phase Shift Keying (BPSK) mapping:
0 -> +sqrt(Eb) = +1
1 -> -sqrt(Eb) = -1
Includes both hard-decision and soft-decision (LLR) demodulators.
"""

from typing import Tuple, Union
import numpy as np


class BPSKModulator:
    """
    BPSK Modulator/Demodulator.
    Constellation ABPSK = {+sqrt(Eb), -sqrt(Eb)}.
    """

    def __init__(self, eb: float = 1.0):
        self.eb = eb
        self.sqrt_eb = np.sqrt(eb)

    def modulate(self, bits: np.ndarray) -> np.ndarray:
        """
        Modulate binary bits (0 or 1) to BPSK symbols (+1, -1).
        """
        bits = np.asarray(bits, dtype=np.uint8).flatten()
        # 0 -> +sqrt(Eb), 1 -> -sqrt(Eb)
        symbols = np.where(bits == 0, self.sqrt_eb, -self.sqrt_eb).astype(np.float64)
        return symbols

    def demodulate_hard(self, received_symbols: np.ndarray) -> np.ndarray:
        """
        Hard-decision demodulation.
        Decision boundary at 0.
        received >= 0 -> bit 0
        received < 0  -> bit 1
        """
        received_symbols = np.asarray(received_symbols, dtype=np.float64).flatten()
        return (received_symbols < 0).astype(np.uint8)

    def demodulate_soft_llr(self, received_symbols: np.ndarray, noise_variance: float) -> np.ndarray:
        """
        Soft-decision Log-Likelihood Ratio (LLR) calculation.
        LLR = ln( P(bit=0 | y) / P(bit=1 | y) ) = 2 * y * sqrt(Eb) / sigma_n^2
        Positive LLR indicates bit 0 is more likely; negative indicates bit 1.
        """
        received_symbols = np.asarray(received_symbols, dtype=np.float64).flatten()
        if noise_variance <= 1e-12:
            noise_variance = 1e-12
        llr = 2.0 * received_symbols * self.sqrt_eb / noise_variance
        return llr
