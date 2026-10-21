"""
Dual-Layer Cryptosystem combining Genetic Algorithm (Layer 1) and DNA Coding (Layer 2).
Handles image formatting, byte-stream conversions, and bit-stream export for channel coding.
"""

from typing import Tuple, Optional, Union
import numpy as np
from PIL import Image
from .ga_layer import GeneticAlgorithmLayer
from .dna_layer import DnaCryptographicLayer


class DualLayerCryptosystem:
    """
    2-Layer Image Cryptosystem as detailed in Section V-B.
    Layer 1: MT-guided Genetic Algorithm (Crossover via S-Box, Mutation via XOR).
    Layer 2: DNA Coding (Rule 1) with reversible DNA Addition.
    """

    def __init__(self,
                 seed1: int = 1234,
                 seed2: Optional[int] = None,
                 seed3: int = 3456,
                 seed4: int = 4567,
                 use_table4_sbox: bool = True):
        self.seed1 = seed1
        self.seed2 = seed2
        self.seed3 = seed3
        self.seed4 = seed4

        self.layer1_ga = GeneticAlgorithmLayer(
            seed1=self.seed1,
            seed2=self.seed2,
            seed3=self.seed3,
            use_table4=use_table4_sbox
        )
        self.layer2_dna = DnaCryptographicLayer(seed4=self.seed4)

    def encrypt_bytes(self, plain_bytes: np.ndarray) -> np.ndarray:
        """Execute 2-layer encryption on 1D byte array."""
        l1_out = self.layer1_ga.encrypt(plain_bytes)
        l2_out = self.layer2_dna.encrypt(l1_out)
        return l2_out

    def decrypt_bytes(self, cipher_bytes: np.ndarray) -> np.ndarray:
        """Execute 2-layer decryption on 1D byte array."""
        l2_dec = self.layer2_dna.decrypt(cipher_bytes)
        l1_dec = self.layer1_ga.decrypt(l2_dec)
        return l1_dec

    def encrypt_image(self, image_arr: np.ndarray) -> Tuple[np.ndarray, Tuple]:
        """
        Encrypt a 2D (grayscale) or 3D (RGB) numpy array.
        Returns:
            (encrypted_image_array, original_shape)
        """
        orig_shape = image_arr.shape
        flat_bytes = image_arr.flatten().astype(np.uint8)
        enc_bytes = self.encrypt_bytes(flat_bytes)
        enc_img = enc_bytes.reshape(orig_shape)
        return enc_img, orig_shape

    def decrypt_image(self, enc_image_arr: np.ndarray, orig_shape: Optional[Tuple] = None) -> np.ndarray:
        """
        Decrypt an encrypted image numpy array back to its original representation.
        """
        target_shape = orig_shape if orig_shape is not None else enc_image_arr.shape
        flat_bytes = enc_image_arr.flatten().astype(np.uint8)
        dec_bytes = self.decrypt_bytes(flat_bytes)
        return dec_bytes.reshape(target_shape)

    @staticmethod
    def bytes_to_bits(byte_arr: np.ndarray) -> np.ndarray:
        """Convert byte array to binary bitstream (0 and 1 values)."""
        return np.unpackbits(byte_arr.flatten().astype(np.uint8))

    @staticmethod
    def bits_to_bytes(bit_arr: np.ndarray) -> np.ndarray:
        """Convert binary bitstream back to byte array."""
        # Pad with zeros if not multiple of 8
        rem = len(bit_arr) % 8
        if rem != 0:
            bit_arr = np.pad(bit_arr, (0, 8 - rem), 'constant')
        return np.packbits(bit_arr)
