"""
Layer 1: Genetic Algorithm Encryption and Decryption Layer.
Implements the conditional bitwise/bytestream split into Crossover and Mutation,
S-box substitution on Crossover, and MT key XOR on Mutation.
"""

from typing import Tuple, Optional
import numpy as np
from .mt_prng import MersenneTwister
from .sbox import get_table4_sbox, generate_mt_sbox, apply_sbox, apply_inv_sbox


class GeneticAlgorithmLayer:
    """
    Genetic Algorithm Cryptographic Layer (Layer 1).
    Controlled by 3 MT seeds:
    - seed1: Controls conditional selection switch between Crossover and Mutation
    - seed2: Controls S-Box generation (or uses reference Table 4 if None)
    - seed3: Controls Mutation keystream for XOR
    """

    def __init__(self, seed1: int, seed2: Optional[int] = None, seed3: int = 3456, use_table4: bool = True):
        self.seed1 = seed1
        self.seed2 = seed2
        self.seed3 = seed3
        self.use_table4 = use_table4

        if self.use_table4:
            self.sbox, self.inv_sbox = get_table4_sbox()
        else:
            self.sbox, self.inv_sbox = generate_mt_sbox(self.seed2 if self.seed2 is not None else 2468)

    def encrypt(self, plain_bytes: np.ndarray) -> np.ndarray:
        """
        Encrypt a 1D array of uint8 bytes using Layer 1 (GA).
        """
        plain_bytes = np.asarray(plain_bytes, dtype=np.uint8).flatten()
        n = len(plain_bytes)

        # Generate Key1_MT selection switch bits (1 bit per byte)
        mt1 = MersenneTwister(self.seed1)
        selector_bits = mt1.random_bits(n)  # 0 or 1
        crossover_mask = (selector_bits == 0)
        mutation_mask = ~crossover_mask

        # Crossover branch: S-Box substitution
        crossover_bytes = plain_bytes[crossover_mask]
        c_sub = apply_sbox(crossover_bytes, self.sbox)

        # Mutation branch: XOR with Key3_MT
        mutation_bytes = plain_bytes[mutation_mask]
        mt3 = MersenneTwister(self.seed3)
        key3_bytes = mt3.random_bytes(len(mutation_bytes))
        m_xor = np.bitwise_xor(mutation_bytes, key3_bytes)

        # Conditional merge back into 1D stream
        encrypted_bytes = np.empty(n, dtype=np.uint8)
        encrypted_bytes[crossover_mask] = c_sub
        encrypted_bytes[mutation_mask] = m_xor

        return encrypted_bytes

    def decrypt(self, encrypted_bytes: np.ndarray) -> np.ndarray:
        """
        Decrypt a 1D array of uint8 bytes using Layer 1 (GA inverse).
        """
        encrypted_bytes = np.asarray(encrypted_bytes, dtype=np.uint8).flatten()
        n = len(encrypted_bytes)

        # Re-generate Key1_MT selection switch
        mt1 = MersenneTwister(self.seed1)
        selector_bits = mt1.random_bits(n)
        crossover_mask = (selector_bits == 0)
        mutation_mask = ~crossover_mask

        # Crossover branch: Inverse S-Box substitution
        c_sub = encrypted_bytes[crossover_mask]
        c_orig = apply_inv_sbox(c_sub, self.inv_sbox)

        # Mutation branch: Re-XOR with Key3_MT
        m_xor = encrypted_bytes[mutation_mask]
        mt3 = MersenneTwister(self.seed3)
        key3_bytes = mt3.random_bytes(len(m_xor))
        m_orig = np.bitwise_xor(m_xor, key3_bytes)

        # Conditional merge back to original stream
        decrypted_bytes = np.empty(n, dtype=np.uint8)
        decrypted_bytes[crossover_mask] = c_orig
        decrypted_bytes[mutation_mask] = m_orig

        return decrypted_bytes
