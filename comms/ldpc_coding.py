"""
Low-Density Parity-Check (LDPC) Coding Module.
Implements Irregular Repeat-Accumulate (IRA) LDPC codes with:
- Linear time encoding via dual-diagonal lower-triangular parity matrix H2 (Section III)
- Iterative Belief Propagation (Log-Domain Sum-Product / Min-Sum) decoder on Tanner graph (Section IV-E & Fig 5)
- Support for customizable block lengths (e.g. N=64800 matching paper, or scalable N for rapid simulation).
"""

from typing import Tuple, List, Optional
import numpy as np
from scipy import sparse


class IrregularLDPCCodec:
    """
    Irregular LDPC Codec with dual-diagonal accumulator parity structure.
    H = [H1 | H2], where:
      H1 is (M x K) sparse systematic matrix
      H2 is (M x M) dual-diagonal lower-triangular matrix:
         H2[i, i] = 1, H2[i, i-1] = 1 (for i > 0)
    Codeword c = [s | p] where:
      s is information bits of length K
      p is parity bits of length M
      c satisfies H * c^T = 0 (mod 2)
    """

    def __init__(self, n: int = 1200, k: int = 600, max_iter: int = 25):
        self.n = n
        self.k = k
        self.m = n - k
        self.max_iter = max_iter

        # Construct H1 and H2
        self.H, self.H1 = self._build_ira_parity_check_matrix()

        # Extract graph adjacency for fast belief propagation
        # Check node -> variable nodes
        self.check_to_vars = [np.where(self.H[i, :] > 0)[0] for i in range(self.m)]
        # Variable node -> check nodes
        self.var_to_checks = [np.where(self.H[:, j] > 0)[0] for j in range(self.n)]

    def _build_ira_parity_check_matrix(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Build irregular parity check matrix with dual-diagonal structure.
        """
        rng = np.random.default_rng(12345)
        m, k = self.m, self.k

        # Construct H1: sparse irregular matrix
        H1 = np.zeros((m, k), dtype=np.uint8)
        # Fraction of columns with higher degree
        k_dense = int(0.4 * k)
        deg_high = min(m - 1, max(3, int(0.15 * m)))
        deg_low = 3

        for col in range(k_dense):
            rows = rng.choice(m, size=deg_high, replace=False)
            H1[rows, col] = 1

        for col in range(k_dense, k):
            rows = rng.choice(m, size=deg_low, replace=False)
            H1[rows, col] = 1

        # Construct H2: dual diagonal lower-triangular matrix
        H2 = np.zeros((m, m), dtype=np.uint8)
        for i in range(m):
            H2[i, i] = 1
            if i > 0:
                H2[i, i - 1] = 1

        H = np.hstack([H1, H2])
        return H, H1

    def encode(self, info_bits: np.ndarray) -> np.ndarray:
        """
        Linear-time IRA LDPC encoding.
        H1 * s^T + H2 * p^T = 0 (mod 2)
        => p_0 = (H1 * s)_0
           p_i = p_{i-1} ^ (H1 * s)_i
        """
        s = np.asarray(info_bits, dtype=np.uint8).flatten()
        if len(s) < self.k:
            s = np.pad(s, (0, self.k - len(s)), 'constant')
        elif len(s) > self.k:
            s = s[:self.k]

        # Compute v = H1 * s (mod 2)
        v = (self.H1 @ s) % 2

        # Accumulator for dual-diagonal H2
        p = np.zeros(self.m, dtype=np.uint8)
        acc = 0
        for i in range(self.m):
            acc ^= v[i]
            p[i] = acc

        codeword = np.concatenate([s, p])
        return codeword

    def decode_bp(self, channel_llrs: np.ndarray) -> Tuple[np.ndarray, bool]:
        """
        Iterative Belief Propagation Decoder using Min-Sum / Log-Domain message passing.
        channel_llrs: Array of length n (positive = bit 0, negative = bit 1).
        Returns:
            (decoded_info_bits, success_flag)
        """
        llrs = np.asarray(channel_llrs, dtype=np.float64).flatten()
        if len(llrs) < self.n:
            llrs = np.pad(llrs, (0, self.n - len(llrs)), 'constant')
        elif len(llrs) > self.n:
            llrs = llrs[:self.n]

        # Variable-to-Check messages: q_ij
        # Check-to-Variable messages: r_ji
        # Initialize q_ij = LLR_channel(j)
        m, n = self.m, self.n

        # Use dictionary/lists for sparse message storage
        # r[i, j]: message from check i to variable j
        # q[j, i]: message from variable j to check i
        r = {}
        q = {}
        for j in range(n):
            for i in self.var_to_checks[j]:
                q[(j, i)] = llrs[j]
                r[(i, j)] = 0.0

        success = False
        decoded_bits = np.zeros(n, dtype=np.uint8)

        for iteration in range(self.max_iter):
            # 1. Check Node Update (Min-Sum approximation)
            for i in range(m):
                connected_vars = self.check_to_vars[i]
                if len(connected_vars) == 0:
                    continue

                incoming_q = np.array([q[(j, i)] for j in connected_vars])
                signs = np.sign(incoming_q)
                signs[signs == 0] = 1.0
                mags = np.abs(incoming_q)

                total_sign = np.prod(signs)

                for idx, j in enumerate(connected_vars):
                    # Sign without this variable
                    node_sign = total_sign * signs[idx]
                    # Min magnitude without this variable
                    min_mag = np.min(np.delete(mags, idx))
                    # Normalization factor for min-sum
                    r[(i, j)] = 0.85 * node_sign * min_mag

            # 2. Variable Node Update & Marginal LLR
            total_llrs = np.zeros(n, dtype=np.float64)
            for j in range(n):
                incoming_r = sum(r[(i, j)] for i in self.var_to_checks[j])
                total_llrs[j] = llrs[j] + incoming_r

                # Update outgoing variable-to-check messages
                for i in self.var_to_checks[j]:
                    q[(j, i)] = total_llrs[j] - r[(i, j)]

            # 3. Hard Decision & Parity Check Stop Criterion
            decoded_bits = (total_llrs < 0).astype(np.uint8)
            syndrome = (self.H @ decoded_bits) % 2
            if not np.any(syndrome):
                success = True
                break

        return decoded_bits[:self.k], success
