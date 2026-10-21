"""
Mersenne Twister (MT19937) Pseudo-Random Number Generator.
Implements the 32-bit MT algorithm according to Matsumoto & Nishimura (1998)
and Section IV-A / Algorithm 1 of the research paper.
"""

from typing import List
import numpy as np


class MersenneTwister:
    """
    32-bit Mersenne Twister (MT19937) PRNG.
    Period: 2^19937 - 1.
    """
    # MT19937 constants
    W = 32
    N = 624
    M = 397
    R = 31
    A = 0x9908B0DF
    U = 11
    D = 0xFFFFFFFF
    S = 7
    B = 0x9D2C5680
    T = 15
    C = 0xEFC60000
    L = 18
    F = 1812433253

    LOWER_MASK = (1 << R) - 1   # 0x7FFFFFFF (r bits)
    UPPER_MASK = (~LOWER_MASK) & 0xFFFFFFFF  # 0x80000000 (w - r bits)

    def __init__(self, seed: int = 5489):
        self.mt = [0] * self.N
        self.index = self.N
        self.seed(seed)

    def seed(self, seed: int):
        """Initialize the state array with a given seed."""
        self.mt[0] = seed & 0xFFFFFFFF
        for i in range(1, self.N):
            self.mt[i] = (self.F * (self.mt[i - 1] ^ (self.mt[i - 1] >> (self.W - 2))) + i) & 0xFFFFFFFF
        self.index = self.N

    def _twist(self):
        """Generate the next n values from the series."""
        for i in range(self.N):
            x = (self.mt[i] & self.UPPER_MASK) + (self.mt[(i + 1) % self.N] & self.LOWER_MASK)
            xA = x >> 1
            if x % 2 != 0:
                xA ^= self.A
            self.mt[i] = self.mt[(i + self.M) % self.N] ^ xA
        self.index = 0

    def extract_number(self) -> int:
        """Extract a tempered 32-bit pseudorandom integer."""
        if self.index >= self.N:
            self._twist()

        y = self.mt[self.index]
        self.index += 1

        # Tempering operations (Algorithm 1, step 5)
        y ^= (y >> self.U) & self.D
        y ^= (y << self.S) & self.B
        y ^= (y << self.T) & self.C
        y ^= (y >> self.L)

        return y & 0xFFFFFFFF

    def random_bytes(self, length: int) -> np.ndarray:
        """Generate an array of pseudorandom bytes (0-255) of given length."""
        words_needed = (length + 3) // 4
        words = [self.extract_number() for _ in range(words_needed)]
        byte_list = []
        for w in words:
            byte_list.append(w & 0xFF)
            byte_list.append((w >> 8) & 0xFF)
            byte_list.append((w >> 16) & 0xFF)
            byte_list.append((w >> 24) & 0xFF)
        return np.array(byte_list[:length], dtype=np.uint8)

    def random_bits(self, length: int) -> np.ndarray:
        """Generate an array of pseudorandom binary bits (0 or 1) of given length."""
        num_bytes = (length + 7) // 8
        raw_bytes = self.random_bytes(num_bytes)
        bits = np.unpackbits(raw_bytes)
        return bits[:length]

    def random_permutation(self, n: int) -> np.ndarray:
        """Generate a pseudo-random permutation of [0, 1, ..., n - 1]."""
        arr = list(range(n))
        # Fisher-Yates shuffle driven by MT
        for i in range(n - 1, 0, -1):
            j = self.extract_number() % (i + 1)
            arr[i], arr[j] = arr[j], arr[i]
        return np.array(arr, dtype=np.int32)
