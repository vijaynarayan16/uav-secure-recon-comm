"""
Layer 2: DNA Coding and Cryptographic Layer.
Implements DNA encoding/decoding using Rule 1 (00->A, 01->G, 10->C, 11->T)
and reversible DNA Addition / Subtraction with MT-generated keystream.
"""

from typing import Tuple
import numpy as np
from .mt_prng import MersenneTwister

# DNA Nucleotide Encodings for Rule 1:
# 00 -> A (0)
# 01 -> G (1)
# 10 -> C (2)
# 11 -> T (3)
BASE_TO_VAL = {'A': 0, 'G': 1, 'C': 2, 'T': 3}
VAL_TO_BASE = {0: 'A', 1: 'G', 2: 'C', 3: 'T'}


class DnaCryptographicLayer:
    """
    DNA Cryptographic Layer (Layer 2).
    Generates DNA keystream from Seed4_MT and performs reversible DNA addition/subtraction.
    """

    def __init__(self, seed4: int = 4567):
        self.seed4 = seed4

    def _bytes_to_dna_bases(self, byte_arr: np.ndarray) -> np.ndarray:
        """
        Convert uint8 bytes to 2-bit DNA base representations (values 0..3).
        Each byte produces 4 bases: [b67, b45, b23, b01].
        Shape: (N, 4) of uint8.
        """
        b0 = (byte_arr >> 6) & 0x03
        b1 = (byte_arr >> 4) & 0x03
        b2 = (byte_arr >> 2) & 0x03
        b3 = byte_arr & 0x03
        return np.column_stack([b0, b1, b2, b3])

    def _dna_bases_to_bytes(self, bases: np.ndarray) -> np.ndarray:
        """
        Convert (N, 4) array of 2-bit DNA bases back to uint8 bytes.
        """
        b0 = bases[:, 0].astype(np.uint8)
        b1 = bases[:, 1].astype(np.uint8)
        b2 = bases[:, 2].astype(np.uint8)
        b3 = bases[:, 3].astype(np.uint8)
        return (b0 << 6) | (b1 << 4) | (b2 << 2) | b3

    def encrypt(self, layer1_bytes: np.ndarray) -> np.ndarray:
        """
        Encrypt Layer 1 output bytes using DNA addition with Key4_MT.
        """
        layer1_bytes = np.asarray(layer1_bytes, dtype=np.uint8).flatten()
        n_bytes = len(layer1_bytes)

        # Generate Key4_MT bytes
        mt4 = MersenneTwister(self.seed4)
        key4_bytes = mt4.random_bytes(n_bytes)

        # Convert to DNA base representations
        msg_bases = self._bytes_to_dna_bases(layer1_bytes)
        key_bases = self._bytes_to_dna_bases(key4_bytes)

        # DNA Addition: (msg + key) mod 4
        enc_bases = (msg_bases + key_bases) % 4

        # Convert back to encrypted bytes
        enc_bytes = self._dna_bases_to_bytes(enc_bases)
        return enc_bytes

    def decrypt(self, encrypted_bytes: np.ndarray) -> np.ndarray:
        """
        Decrypt Layer 2 ciphertext bytes using DNA subtraction with Key4_MT.
        """
        encrypted_bytes = np.asarray(encrypted_bytes, dtype=np.uint8).flatten()
        n_bytes = len(encrypted_bytes)

        # Re-generate Key4_MT bytes
        mt4 = MersenneTwister(self.seed4)
        key4_bytes = mt4.random_bytes(n_bytes)

        # Convert to DNA base representations
        enc_bases = self._bytes_to_dna_bases(encrypted_bytes)
        key_bases = self._bytes_to_dna_bases(key4_bytes)

        # DNA Subtraction: (enc - key) mod 4
        dec_bases = (enc_bases - key_bases) % 4

        # Convert back to decrypted bytes
        dec_bytes = self._dna_bases_to_bytes(dec_bases)
        return dec_bytes
