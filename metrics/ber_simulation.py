"""
Monte Carlo BER vs SNR simulation for UAV FANET scenarios.
Reproduces the Bit Error Rate (BER) curves in Figure 8 of the paper:
- (a) UAV RGs = 1, N = 3 (LOS, 1 relay, 2 relays, 3 relays, LDPC)
- (b) UAV RGs = 2, N = 6 (LOS, 2 relays, 4 relays, 6 relays, LDPC)
- (c) UAV RGs = 3, N = 9 (LOS, 3 relays, 6 relays, 9 relays, LDPC)
"""

from typing import Dict
import numpy as np
from comms.modulation import BPSKModulator
from comms.conv_coding import ConvolutionalCodec
from comms.ldpc_coding import IrregularLDPCCodec
from comms.uav_channel import UAVRelayNetwork


def simulate_ber_scenarios(snr_range: np.ndarray = np.arange(0, 7, 1),
                            num_bits: int = 15000,
                            seed: int = 42) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Run Monte Carlo BER simulation across SNR values for all 3 scenarios.
    """
    np.random.seed(seed)
    mod = BPSKModulator()
    conv = ConvolutionalCodec()
    ldpc = IrregularLDPCCodec(n=1200, k=600, max_iter=25)

    results = {
        'Scenario_A': {'snr_db': snr_range},
        'Scenario_B': {'snr_db': snr_range},
        'Scenario_C': {'snr_db': snr_range}
    }

    # Generate random test bits
    info_bits = np.random.randint(0, 2, num_bits, dtype=np.uint8)

    # Encode with convolutional code for relay curves
    conv_coded = conv.encode(info_bits)
    conv_symbols = mod.modulate(conv_coded)

    # Encode with LDPC for LDPC curves
    ldpc_blocks = num_bits // ldpc.k
    ldpc_info = info_bits[:ldpc_blocks * ldpc.k].reshape((ldpc_blocks, ldpc.k))
    ldpc_coded = np.vstack([ldpc.encode(block) for block in ldpc_info])
    ldpc_symbols = mod.modulate(ldpc_coded.flatten())

    configs = [
        ('Scenario_A', 1, [1, 2, 3]),
        ('Scenario_B', 2, [2, 4, 6]),
        ('Scenario_C', 3, [3, 6, 9])
    ]

    for sc_name, num_clusters, relay_counts in configs:
        fanet = UAVRelayNetwork(num_clusters=num_clusters, drones_per_cluster=max(relay_counts))

        # 1. Direct LOS only
        los_ber = []
        for snr in snr_range:
            rx = fanet.transmit_los(conv_symbols, snr)
            dec = conv.decode_soft(rx, len(info_bits))
            errs = np.sum(info_bits != dec)
            los_ber.append(max(errs / len(info_bits), 1e-7))
        results[sc_name]['LOS only'] = np.array(los_ber)

        # 2. Parallel Relay Branches with Convolutional Coding
        for r_count in relay_counts:
            r_label = f"{r_count} relay" if r_count == 1 else f"{r_count} relays"
            ber_list = []
            for snr in snr_range:
                rx = fanet.transmit_df_relays(conv_symbols, snr, active_relays=r_count)
                dec = conv.decode_soft(rx, len(info_bits))
                errs = np.sum(info_bits != dec)
                ber_list.append(max(errs / len(info_bits), 1e-7))
            results[sc_name][r_label] = np.array(ber_list)

        # 3. LDPC Coded Transmission (using max relays)
        ldpc_ber = []
        for snr in snr_range:
            rx = fanet.transmit_df_relays(ldpc_symbols, snr, active_relays=max(relay_counts))
            rx_blocks = rx.reshape((ldpc_blocks, ldpc.n))
            dec_blocks = []
            for b in range(ldpc_blocks):
                noise_var = 1.0 / (10.0 ** (snr / 10.0))
                llrs = mod.demodulate_soft_llr(rx_blocks[b], noise_var)
                dec_block, _ = ldpc.decode_bp(llrs)
                dec_blocks.append(dec_block)
            dec_ldpc = np.concatenate(dec_blocks)
            errs = np.sum(ldpc_info.flatten() != dec_ldpc)
            ldpc_ber.append(max(errs / len(dec_ldpc), 1e-7))
        results[sc_name]['LDPC'] = np.array(ldpc_ber)

    return results
