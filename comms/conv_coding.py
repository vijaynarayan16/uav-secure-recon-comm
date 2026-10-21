"""
Convolutional Encoder and Viterbi Decoder.
Parameters matching Section III of the paper:
- Rate R = 1/2
- Constraint length K = 7
- Code generators: 171 and 133 (octal)
"""

from typing import Tuple, List
import numpy as np


class ConvolutionalCodec:
    """
    NASA Standard (171, 133) Rate 1/2, Constraint Length 7 Convolutional Code.
    Generators:
        g1 = 171 (octal) = 1111001 (binary)
        g2 = 133 (octal) = 1011011 (binary)
    """

    def __init__(self):
        self.k = 7
        self.num_states = 1 << (self.k - 1)  # 2^6 = 64 states
        self.g1 = 0o171  # 0b1111001 (121)
        self.g2 = 0o133  # 0b1011011 (91)

        # Precompute state transitions:
        # state is 6 bits: (s5, s4, s3, s2, s1, s0)
        # When new bit b enters, 7-bit register is (b << 6) | state
        # Next state is register >> 1 = (b << 5) | (state >> 1)
        self.next_state = np.zeros((self.num_states, 2), dtype=np.int32)
        self.output_bits = np.zeros((self.num_states, 2, 2), dtype=np.uint8)

        # Precompute reverse transitions for Viterbi decoding
        # For each next_state, which (prev_state, input_bit) led to it
        self.prev_transitions = [[] for _ in range(self.num_states)]

        for state in range(self.num_states):
            for b in (0, 1):
                reg = (b << 6) | state
                out1 = bin(reg & self.g1).count('1') % 2
                out2 = bin(reg & self.g2).count('1') % 2
                n_state = (b << 5) | (state >> 1)

                self.next_state[state, b] = n_state
                self.output_bits[state, b, 0] = out1
                self.output_bits[state, b, 1] = out2

                self.prev_transitions[n_state].append((state, b, out1, out2))

    def encode(self, bits: np.ndarray, flush_tail: bool = True) -> np.ndarray:
        """
        Encode an input stream of binary bits.
        If flush_tail is True, adds K-1 = 6 zero bits to flush encoder state back to 0.
        """
        bits = np.asarray(bits, dtype=np.uint8).flatten()
        if flush_tail:
            bits = np.concatenate([bits, np.zeros(self.k - 1, dtype=np.uint8)])

        n_bits = len(bits)
        encoded = np.empty(n_bits * 2, dtype=np.uint8)

        state = 0
        idx = 0
        for b in bits:
            encoded[idx] = self.output_bits[state, b, 0]
            encoded[idx + 1] = self.output_bits[state, b, 1]
            state = self.next_state[state, b]
            idx += 2

        return encoded

    def decode_hard(self, coded_bits: np.ndarray, orig_length: int) -> np.ndarray:
        """
        Viterbi Hard-Decision Decoder using Hamming distance.
        Decodes back to original length.
        """
        coded_bits = np.asarray(coded_bits, dtype=np.uint8).flatten()
        n_steps = len(coded_bits) // 2

        # Path metrics: initialized to infinity except state 0
        INF = 1e9
        path_metric = np.full(self.num_states, INF, dtype=np.float64)
        path_metric[0] = 0.0

        # Backpointers: history[step, state] = (prev_state, bit)
        history = np.zeros((n_steps, self.num_states, 2), dtype=np.int32)

        for t in range(n_steps):
            r0 = coded_bits[2 * t]
            r1 = coded_bits[2 * t + 1]

            new_metric = np.full(self.num_states, INF, dtype=np.float64)

            for s_next in range(self.num_states):
                best_m = INF
                best_prev = 0
                best_b = 0

                for (s_prev, b, out0, out1) in self.prev_transitions[s_next]:
                    # Hamming branch metric
                    bm = (r0 ^ out0) + (r1 ^ out1)
                    total_m = path_metric[s_prev] + bm
                    if total_m < best_m:
                        best_m = total_m
                        best_prev = s_prev
                        best_b = b

                new_metric[s_next] = best_m
                history[t, s_next, 0] = best_prev
                history[t, s_next, 1] = best_b

            path_metric = new_metric

        # Traceback from best ending state (or state 0 if flushed)
        curr_state = 0 if np.all(path_metric[0] < INF) else int(np.argmin(path_metric))
        decoded_bits = np.empty(n_steps, dtype=np.uint8)

        for t in range(n_steps - 1, -1, -1):
            prev_s = history[t, curr_state, 0]
            bit = history[t, curr_state, 1]
            decoded_bits[t] = bit
            curr_state = prev_s

        return decoded_bits[:orig_length]

    def decode_soft(self, received_symbols: np.ndarray, orig_length: int) -> np.ndarray:
        """
        Viterbi Soft-Decision Decoder using Euclidean distance on BPSK symbols.
        Symbol mapping: 0 -> +1.0, 1 -> -1.0.
        """
        rx = np.asarray(received_symbols, dtype=np.float64).flatten()
        n_steps = len(rx) // 2

        INF = 1e9
        path_metric = np.full(self.num_states, INF, dtype=np.float64)
        path_metric[0] = 0.0

        history = np.zeros((n_steps, self.num_states, 2), dtype=np.int32)

        for t in range(n_steps):
            y0 = rx[2 * t]
            y1 = rx[2 * t + 1]

            new_metric = np.full(self.num_states, INF, dtype=np.float64)

            for s_next in range(self.num_states):
                best_m = INF
                best_prev = 0
                best_b = 0

                for (s_prev, b, out0, out1) in self.prev_transitions[s_next]:
                    # BPSK reference symbols (+1 for 0, -1 for 1)
                    c0 = 1.0 if out0 == 0 else -1.0
                    c1 = 1.0 if out1 == 0 else -1.0
                    bm = (y0 - c0) ** 2 + (y1 - c1) ** 2
                    total_m = path_metric[s_prev] + bm
                    if total_m < best_m:
                        best_m = total_m
                        best_prev = s_prev
                        best_b = b

                new_metric[s_next] = best_m
                history[t, s_next, 0] = best_prev
                history[t, s_next, 1] = best_b

            path_metric = new_metric

        curr_state = 0 if np.all(path_metric[0] < INF) else int(np.argmin(path_metric))
        decoded_bits = np.empty(n_steps, dtype=np.uint8)

        for t in range(n_steps - 1, -1, -1):
            prev_s = history[t, curr_state, 0]
            bit = history[t, curr_state, 1]
            decoded_bits[t] = bit
            curr_state = prev_s

        return decoded_bits[:orig_length]
