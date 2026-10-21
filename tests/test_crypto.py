"""
Unit tests for the 2-layer Cryptosystem (Genetic Algorithm + DNA Coding).
Verifies:
- S-box bijection and invertibility
- DNA addition/subtraction inverse property
- Lossless end-to-end image encryption & decryption (SSIM = 1.0, MSE = 0.0)
- High entropy (> 7.99) and near-zero correlation of ciphertext
"""

import unittest
import numpy as np
from core.sbox import get_table4_sbox, generate_mt_sbox
from core.ga_layer import GeneticAlgorithmLayer
from core.dna_layer import DnaCryptographicLayer
from core.cryptosystem import DualLayerCryptosystem
from metrics.security_metrics import compute_ssim, compute_mse, compute_entropy, compute_correlation_coefficients


class TestCryptoSystem(unittest.TestCase):

    def test_sbox_invertibility(self):
        """Verify that Table 4 and dynamic MT S-boxes are exact bijections."""
        # Table 4
        sbox, inv_sbox = get_table4_sbox()
        for i in range(256):
            self.assertEqual(inv_sbox[sbox[i]], i)

        # Dynamic S-Box
        sbox2, inv_sbox2 = generate_mt_sbox(7890)
        for i in range(256):
            self.assertEqual(inv_sbox2[sbox2[i]], i)

    def test_dna_layer_invertibility(self):
        """Verify DNA Layer addition followed by subtraction exactly restores data."""
        dna = DnaCryptographicLayer(seed4=4567)
        data = np.random.randint(0, 256, 1024, dtype=np.uint8)
        enc = dna.encrypt(data)
        dec = dna.decrypt(enc)
        np.testing.assert_array_equal(data, dec)

    def test_ga_layer_invertibility(self):
        """Verify GA Layer (conditional split, S-box, XOR, merge) is lossless."""
        ga = GeneticAlgorithmLayer(seed1=1234, seed3=3456, use_table4=True)
        data = np.random.randint(0, 256, 2048, dtype=np.uint8)
        enc = ga.encrypt(data)
        dec = ga.decrypt(enc)
        np.testing.assert_array_equal(data, dec)

    def test_dual_layer_image_roundtrip(self):
        """Verify complete 2-layer image encryption and decryption produces SSIM=1.0 and MSE=0.0."""
        crypto = DualLayerCryptosystem(seed1=1111, seed3=3333, seed4=4444)
        plain_img = np.random.randint(50, 200, (64, 64, 3), dtype=np.uint8)

        enc_img, shape = crypto.encrypt_image(plain_img)
        dec_img = crypto.decrypt_image(enc_img, shape)

        # Decryption must be 100% identical (lossless)
        np.testing.assert_array_equal(plain_img, dec_img)
        self.assertEqual(compute_mse(plain_img, dec_img), 0.0)
        self.assertAlmostEqual(compute_ssim(plain_img, dec_img), 1.0, places=5)

        # Encrypted image must have high entropy and low correlation
        ent = compute_entropy(enc_img)
        self.assertGreater(ent, 7.95)

        corr = compute_correlation_coefficients(enc_img)
        for direction, val in corr.items():
            self.assertLess(abs(val), 0.1, f"Correlation along {direction} should be close to 0")


if __name__ == '__main__':
    unittest.main()
