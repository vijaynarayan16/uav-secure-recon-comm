"""
MT-based S-Box and Inverse S-Box module.
Includes the reference S-box from Table 4 of the paper (with 0-255 mapping),
dynamic MT-based S-box generation from Seed2_MT, and substitution functions.
"""

from typing import Tuple, List
import numpy as np
from .mt_prng import MersenneTwister

# Table 4 from the paper (16x16, 256 elements mapped to 0..255)
# In the original paper, values are 1..256 (MATLAB 1-based indexing)
# Element at (row 12, col 9) is corrected to 128 from typographical duplicate 28.
TABLE_4_ORIGINAL = [
    [101, 180, 248,  57, 112, 144, 187,  74,  60, 217,  61, 241,  91, 157, 237, 107],
    [204, 179, 202, 124, 167,  54, 236,  84,  10,  31,  90, 109, 245, 192, 222,  82],
    [ 14,  94,  44, 235,  36,  95, 152,   1, 249, 104,  18, 122, 250, 246, 166,  98],
    [223,  24, 251, 184, 242, 230,  87, 119, 203,  78, 148,  76, 170,  28,  11, 178],
    [193, 195,  34,  83, 201,  86, 240,  80, 134,  26, 219, 111, 160,  75, 226,   8],
    [ 65, 158,  22,  21, 105,  69,  20, 211, 228,  56,  38, 113,  17,  35,  67,  55],
    [ 47, 106, 221, 229,  51, 125, 126, 143, 127,  43, 177, 232,  46, 161, 238,  70],
    [171,  92,  49,  66,  81, 200, 162, 100, 244,   4, 135,  89, 169, 199, 181, 146],
    [ 25, 142, 133, 120, 256,  19, 188,   2,  40, 150,  16, 190, 156, 197, 253,  29],
    [ 73,  12,   5,   3,  23, 196, 136, 173, 172,  58, 254, 210, 191,  33, 185, 129],
    [145, 194, 186, 175, 138, 252, 239, 208,  37, 227, 206,   9,  64, 117,   6,  32],
    [116, 137,  13, 141,  52,  39, 182, 164, 225,  72, 121, 174, 110, 213,  48, 231],
    [212, 132, 115,  59,  53, 139, 159,  79, 130, 128, 224,  50, 151, 140,  99, 154],
    [ 77, 218,  63, 205,  96, 209, 155,  85, 214,  71, 103, 149, 102, 147,   7,  88],
    [ 93, 165, 247, 123,  97, 168, 183, 243, 220, 108, 176, 233, 216,  27, 255,  30],
    [234, 207,  68, 153,  62, 131,  42, 118, 198, 215,  15, 189,  45, 114, 163,  41]
]

# Standard 0-255 mapped S-box from Table 4:
TABLE_4_SBOX = np.array([x - 1 for row in TABLE_4_ORIGINAL for x in row], dtype=np.uint8)


def get_table4_sbox() -> Tuple[np.ndarray, np.ndarray]:
    """Return (sbox, inv_sbox) based on Table 4 from the paper."""
    sbox = TABLE_4_SBOX.copy()
    inv_sbox = np.zeros(256, dtype=np.uint8)
    for i in range(256):
        inv_sbox[sbox[i]] = i
    return sbox, inv_sbox


def generate_mt_sbox(seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate an MT-based S-box using Seed2_MT via pseudo-random permutation.
    Returns:
        (sbox, inv_sbox) as uint8 numpy arrays of length 256.
    """
    mt = MersenneTwister(seed)
    sbox = mt.random_permutation(256).astype(np.uint8)
    inv_sbox = np.zeros(256, dtype=np.uint8)
    for i in range(256):
        inv_sbox[sbox[i]] = i
    return sbox, inv_sbox


def apply_sbox(data: np.ndarray, sbox: np.ndarray) -> np.ndarray:
    """Apply S-box substitution to an array of bytes."""
    return sbox[data]


def apply_inv_sbox(data: np.ndarray, inv_sbox: np.ndarray) -> np.ndarray:
    """Apply Inverse S-box substitution to an array of bytes."""
    return inv_sbox[data]
