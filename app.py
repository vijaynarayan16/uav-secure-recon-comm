"""
Flask Web Application for Interactive Simulation & Cloud Deployment on Render.
Provides an interactive dashboard to encrypt military reconnaissance images,
simulate transmission across multi-hop UAV relay networks, and inspect metrics.
"""

import os
import io
import base64
import time
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from flask import Flask, render_template_string, request, jsonify

from core.cryptosystem import DualLayerCryptosystem
from comms.modulation import BPSKModulator
from comms.conv_coding import ConvolutionalCodec
from comms.ldpc_coding import IrregularLDPCCodec
from comms.uav_channel import UAVRelayNetwork
from metrics.security_metrics import (
    evaluate_image_security, compute_ssim, compute_dft_spectrum
)
from test_images.create_samples import generate_aerial_recon_image

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>UAV Military Reconnaissance Secure Communication Dashboard</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
</head>
<body class="bg-slate-950 text-slate-100 min-h-screen font-sans antialiased">
    <!-- Header -->
    <header class="border-b border-emerald-900/50 bg-slate-900/80 backdrop-blur sticky top-0 z-50">
        <div class="max-w-7xl mx-auto px-4 py-4 flex flex-wrap items-center justify-between gap-4">
            <div class="flex items-center space-x-3">
                <div class="w-10 h-10 rounded-lg bg-emerald-500/20 border border-emerald-500/40 flex items-center justify-center text-emerald-400 text-xl font-bold">
                    <i class="fa-solid fa-satellite-dish"></i>
                </div>
                <div>
                    <h1 class="text-xl font-bold tracking-tight text-white flex items-center gap-2">
                        FANET UAV Reconnaissance Cryptosystem
                        <span class="text-xs font-semibold px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-400 border border-emerald-500/30">IEEE Access 2024</span>
                    </h1>
                    <p class="text-xs text-slate-400">Genetic Algorithm + DNA Coding over Multi-Hop UAV Relays</p>
                </div>
            </div>
            <div class="flex items-center gap-3">
                <a href="#about" class="text-xs text-slate-400 hover:text-emerald-400 transition">About Paper</a>
                <span class="text-slate-700">|</span>
                <span class="inline-flex items-center gap-1.5 text-xs text-emerald-400">
                    <span class="w-2 h-2 rounded-full bg-emerald-500 animate-pulse"></span> System Online
                </span>
            </div>
        </div>
    </header>

    <main class="max-w-7xl mx-auto px-4 py-8 space-y-8">
        <!-- Control Panel -->
        <section class="bg-slate-900/90 border border-slate-800 rounded-xl p-6 shadow-xl">
            <h2 class="text-lg font-semibold text-white mb-4 flex items-center gap-2">
                <i class="fa-solid fa-sliders text-emerald-400"></i> Simulation Parameters & Target Selection
            </h2>
            <form id="simForm" class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
                <!-- Preset Target -->
                <div>
                    <label class="block text-xs font-medium text-slate-400 uppercase tracking-wider mb-2">Reconnaissance Target</label>
                    <select id="targetSelect" class="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-emerald-500">
                        <option value="airfield_552">MAR20 Military Airfield (Target 552)</option>
                        <option value="hangar_550">Aircraft Hangar Zone (Target 550)</option>
                        <option value="runway_17">Tactical Runway (Target 17)</option>
                    </select>
                </div>

                <!-- Channel Coding -->
                <div>
                    <label class="block text-xs font-medium text-slate-400 uppercase tracking-wider mb-2">Channel Coding Scheme</label>
                    <select id="codeSelect" class="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-emerald-500">
                        <option value="conv">NASA Convolutional Code (R=1/2, K=7)</option>
                        <option value="ldpc">Irregular IRA LDPC (Dual-Diagonal H)</option>
                    </select>
                </div>

                <!-- Channel SNR -->
                <div>
                    <div class="flex justify-between items-center mb-2">
                        <label class="text-xs font-medium text-slate-400 uppercase tracking-wider">Channel SNR (Eb/N0)</label>
                        <span id="snrVal" class="text-xs font-bold text-emerald-400 bg-emerald-500/10 px-2 py-0.5 rounded">8.0 dB</span>
                    </div>
                    <input id="snrRange" type="range" min="0" max="14" step="1" value="8" class="w-full accent-emerald-500 cursor-pointer" oninput="document.getElementById('snrVal').innerText = this.value + '.0 dB'">
                </div>

                <!-- UAV Network Topology -->
                <div>
                    <label class="block text-xs font-medium text-slate-400 uppercase tracking-wider mb-2">UAV Relays (Clusters × Drones)</label>
                    <select id="uavSelect" class="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-emerald-500">
                        <option value="3x3">3 Clusters × 3 Relays (9 UAVs Total)</option>
                        <option value="2x2">2 Clusters × 2 Relays (4 UAVs Total)</option>
                        <option value="1x3">1 Cluster × 3 Relays (3 UAVs Total)</option>
                        <option value="1x1">Direct Line-of-Sight (1 Hop, 0 Relays)</option>
                    </select>
                </div>

                <div class="col-span-full flex flex-wrap justify-between items-center gap-4 pt-2 border-t border-slate-800">
                    <div class="text-xs text-slate-400 flex items-center gap-4">
                        <span><i class="fa-solid fa-key text-emerald-400"></i> MT Key Space: <strong>~2^212</strong></span>
                        <span><i class="fa-solid fa-dna text-emerald-400"></i> DNA Rule: <strong>Rule 1</strong></span>
                        <span><i class="fa-solid fa-table-cells text-emerald-400"></i> S-Box: <strong>Table 4 (16×16)</strong></span>
                    </div>
                    <button type="submit" id="runBtn" class="bg-emerald-600 hover:bg-emerald-500 text-white font-semibold px-6 py-2.5 rounded-lg text-sm shadow-lg shadow-emerald-900/30 transition flex items-center gap-2">
                        <i class="fa-solid fa-play"></i> Run Encrypt & Multi-Hop Transmission
                    </button>
                </div>
            </form>
        </section>

        <!-- Loading State -->
        <div id="loader" class="hidden text-center py-12">
            <div class="inline-block animate-spin rounded-full h-12 w-12 border-4 border-emerald-500 border-t-transparent"></div>
            <p class="text-sm text-slate-400 mt-4">Running 2-Layer Encryption, Rayleigh Channel Fading, & Destination Decoding...</p>
        </div>

        <!-- Visual Image Triplet -->
        <section id="resultsSection" class="space-y-8">
            <div class="grid grid-cols-1 md:grid-cols-3 gap-6">
                <!-- Plain Image -->
                <div class="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden shadow-lg">
                    <div class="bg-slate-800/60 px-4 py-3 border-b border-slate-800 flex justify-between items-center">
                        <span class="text-xs font-semibold uppercase text-slate-300 flex items-center gap-2">
                            <span class="w-2 h-2 rounded-full bg-blue-400"></span> 1. Plain Reconnaissance Target
                        </span>
                        <span id="plainEntropyBadge" class="text-xs text-slate-400 font-mono">H: -</span>
                    </div>
                    <div class="p-4 flex justify-center bg-black/40">
                        <img id="imgPlain" src="" alt="Click Run to generate" class="w-64 h-64 object-cover rounded border border-slate-800 text-xs text-slate-500">
                    </div>
                </div>

                <!-- Encrypted Image -->
                <div class="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden shadow-lg">
                    <div class="bg-slate-800/60 px-4 py-3 border-b border-slate-800 flex justify-between items-center">
                        <span class="text-xs font-semibold uppercase text-slate-300 flex items-center gap-2">
                            <span class="w-2 h-2 rounded-full bg-red-400"></span> 2. GA + DNA Encrypted
                        </span>
                        <span id="encEntropyBadge" class="text-xs text-emerald-400 font-mono font-bold">H: -</span>
                    </div>
                    <div class="p-4 flex justify-center bg-black/40">
                        <img id="imgEncrypted" src="" alt="Click Run to generate" class="w-64 h-64 object-cover rounded border border-slate-800 text-xs text-slate-500">
                    </div>
                </div>

                <!-- Decrypted Image -->
                <div class="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden shadow-lg">
                    <div class="bg-slate-800/60 px-4 py-3 border-b border-slate-800 flex justify-between items-center">
                        <span class="text-xs font-semibold uppercase text-slate-300 flex items-center gap-2">
                            <span class="w-2 h-2 rounded-full bg-emerald-400"></span> 3. Restored at Destination
                        </span>
                        <span id="ssimBadge" class="text-xs text-emerald-400 font-mono font-bold">SSIM: -</span>
                    </div>
                    <div class="p-4 flex justify-center bg-black/40">
                        <img id="imgRestored" src="" alt="Click Run to generate" class="w-64 h-64 object-cover rounded border border-slate-800 text-xs text-slate-500">
                    </div>
                </div>
            </div>

            <!-- Quantitative Metrics Table -->
            <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
                <!-- Metrics Card -->
                <div class="bg-slate-900 border border-slate-800 rounded-xl p-6 shadow-xl">
                    <h3 class="text-sm font-semibold text-white uppercase tracking-wider mb-4 flex items-center gap-2">
                        <i class="fa-solid fa-chart-simple text-emerald-400"></i> Cryptographic & Communication Metrics
                    </h3>
                    <div class="overflow-x-auto">
                        <table class="w-full text-left text-xs">
                            <thead class="text-slate-400 border-b border-slate-800">
                                <tr>
                                    <th class="py-2">Metric</th>
                                    <th class="py-2">Measured</th>
                                    <th class="py-2">Ideal / Paper Target</th>
                                </tr>
                            </thead>
                            <tbody class="divide-y divide-slate-800 font-mono text-slate-300">
                                <tr>
                                    <td class="py-2.5 font-sans font-medium text-white">Reconstruction SSIM</td>
                                    <td id="m_ssim" class="py-2.5 text-emerald-400 font-bold">-</td>
                                    <td class="py-2.5 text-slate-500">1.000000 (Lossless)</td>
                                </tr>
                                <tr>
                                    <td class="py-2.5 font-sans font-medium text-white">Encrypted Entropy (H_E)</td>
                                    <td id="m_he" class="py-2.5 text-emerald-400 font-bold">-</td>
                                    <td class="py-2.5 text-slate-500">&gt; 7.9990 (Max: 8.0)</td>
                                </tr>
                                <tr>
                                    <td class="py-2.5 font-sans font-medium text-white">Horizontal Correlation (H)</td>
                                    <td id="m_corr_h" class="py-2.5 text-emerald-400">-</td>
                                    <td class="py-2.5 text-slate-500">~ 0.00</td>
                                </tr>
                                <tr>
                                    <td class="py-2.5 font-sans font-medium text-white">Vertical Correlation (V)</td>
                                    <td id="m_corr_v" class="py-2.5 text-emerald-400">-</td>
                                    <td class="py-2.5 text-slate-500">~ 0.00</td>
                                </tr>
                                <tr>
                                    <td class="py-2.5 font-sans font-medium text-white">Diagonal Correlation (D)</td>
                                    <td id="m_corr_d" class="py-2.5 text-emerald-400">-</td>
                                    <td class="py-2.5 text-slate-500">~ 0.00</td>
                                </tr>
                                <tr>
                                    <td class="py-2.5 font-sans font-medium text-white">Mean Squared Error (MSE)</td>
                                    <td id="m_mse" class="py-2.5">-</td>
                                    <td class="py-2.5 text-slate-500">7644 - 10551</td>
                                </tr>
                                <tr>
                                    <td class="py-2.5 font-sans font-medium text-white">Peak SNR (PSNR)</td>
                                    <td id="m_psnr" class="py-2.5">-</td>
                                    <td class="py-2.5 text-slate-500">&lt; 10.0 dB</td>
                                </tr>
                                <tr>
                                    <td class="py-2.5 font-sans font-medium text-white">Post-Decoding BER</td>
                                    <td id="m_ber" class="py-2.5 text-emerald-400 font-bold">-</td>
                                    <td class="py-2.5 text-slate-500">&lt; 1e-4</td>
                                </tr>
                                <tr>
                                    <td class="py-2.5 font-sans font-medium text-white">Encryption Latency</td>
                                    <td id="m_time" class="py-2.5">-</td>
                                    <td class="py-2.5 text-slate-500">&lt; 0.72 s</td>
                                </tr>
                            </tbody>
                        </table>
                    </div>
                </div>

                <!-- Histograms & DFT Preview -->
                <div class="bg-slate-900 border border-slate-800 rounded-xl p-6 shadow-xl flex flex-col justify-between">
                    <div>
                        <h3 class="text-sm font-semibold text-white uppercase tracking-wider mb-4 flex items-center gap-2">
                            <i class="fa-solid fa-wave-square text-emerald-400"></i> Spectral & Histogram Uniformity
                        </h3>
                        <p class="text-xs text-slate-400 mb-4">
                            The Discrete Fourier Transform (DFT) demonstrates conversion of spatial aerial structures into uniform 2D white noise.
                        </p>
                    </div>
                    <div class="bg-black/40 rounded-lg p-2 border border-slate-800 flex justify-center">
                        <img id="imgDft" src="" alt="Click Run to generate DFT Spectrum" class="w-full max-h-56 object-contain rounded text-xs text-slate-500">
                    </div>
                </div>
            </div>
        </section>

        <!-- About Section -->
        <section id="about" class="bg-slate-900/60 border border-slate-800/80 rounded-xl p-6 text-xs text-slate-400 space-y-3">
            <h3 class="text-sm font-semibold text-white">About the IEEE Access 2024 Research</h3>
            <p>
                In military Flying Ad-Hoc Networks (FANETs), battery-powered Class-1 UAVs operate in hostile electronic warfare environments. This project replicates the dual-layer cryptosystem engineered by Alexan et al.:
            </p>
            <ul class="list-disc pl-5 space-y-1">
                <li><strong>Layer 1 (Genetic Algorithm):</strong> Mersenne Twister key bit switches route bytes dynamically to Crossover (Table 4 non-linear S-Box substitution) and Mutation (MT Key3 XOR).</li>
                <li><strong>Layer 2 (DNA Coding):</strong> Converts bytes to biological DNA bases using Rule 1, applying reversible modulo-4 DNA matrix addition.</li>
                <li><strong>Transmission:</strong> Encrypted data is modulated (BPSK) and transmitted across multi-hop Decode-and-Forward (DF) UAV relays under flat Rayleigh fading and AWGN with destination Equal Gain Combining (EGC).</li>
            </ul>
        </section>
    </main>

    <footer class="border-t border-slate-800/80 bg-slate-900/40 py-6 text-center text-xs text-slate-500">
        Deployed on Render • IEEE Access (2024) UAV Reconnaissance Cryptosystem
    </footer>

    <script>
        async function runSimulation() {
            const btn = document.getElementById('runBtn');
            const loader = document.getElementById('loader');
            btn.disabled = true;
            btn.classList.add('opacity-50');
            loader.classList.remove('hidden');

            const payload = {
                target: document.getElementById('targetSelect').value,
                coding: document.getElementById('codeSelect').value,
                snr: parseFloat(document.getElementById('snrRange').value),
                topology: document.getElementById('uavSelect').value
            };

            try {
                const res = await fetch('/api/simulate', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(payload)
                });
                const data = await res.json();

                if (data.status === 'success') {
                    document.getElementById('imgPlain').src = 'data:image/png;base64,' + data.images.plain;
                    document.getElementById('imgEncrypted').src = 'data:image/png;base64,' + data.images.encrypted;
                    document.getElementById('imgRestored').src = 'data:image/png;base64,' + data.images.restored;
                    document.getElementById('imgDft').src = 'data:image/png;base64,' + data.images.dft;

                    document.getElementById('m_ssim').innerText = data.metrics.ssim.toFixed(6);
                    document.getElementById('m_he').innerText = data.metrics.entropy_enc.toFixed(5);
                    document.getElementById('m_corr_h').innerText = data.metrics.corr_h.toFixed(5);
                    document.getElementById('m_corr_v').innerText = data.metrics.corr_v.toFixed(5);
                    document.getElementById('m_corr_d').innerText = data.metrics.corr_d.toFixed(5);
                    document.getElementById('m_mse').innerText = data.metrics.mse.toFixed(2);
                    document.getElementById('m_psnr').innerText = data.metrics.psnr.toFixed(2) + ' dB';
                    document.getElementById('m_ber').innerText = data.metrics.ber.toExponential(2);
                    document.getElementById('m_time').innerText = data.metrics.encryption_time.toFixed(3) + ' s';

                    document.getElementById('plainEntropyBadge').innerText = 'H: ' + data.metrics.entropy_plain.toFixed(2);
                    document.getElementById('encEntropyBadge').innerText = 'H: ' + data.metrics.entropy_enc.toFixed(4);
                    document.getElementById('ssimBadge').innerText = 'SSIM: ' + data.metrics.ssim.toFixed(4);
                } else {
                    alert('Server error: ' + (data.message || 'Unknown error'));
                }
            } catch (err) {
                alert('Simulation error: ' + err);
            } finally {
                btn.disabled = false;
                btn.classList.remove('opacity-50');
                loader.classList.add('hidden');
            }
        }

        document.getElementById('simForm').addEventListener('submit', function(e) {
            e.preventDefault();
            runSimulation();
        });
    </script>
</body>
</html>
"""


def arr_to_base64_png(arr: np.ndarray) -> str:
    """Convert numpy array (image) to base64 PNG string."""
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def fig_to_base64_png(fig) -> str:
    """Convert matplotlib figure to base64 PNG string."""
    buffered = io.BytesIO()
    fig.savefig(buffered, format="PNG", bbox_inches='tight', facecolor=fig.get_facecolor(), dpi=100)
    plt.close(fig)
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route('/api/health')
def health():
    return jsonify({"status": "healthy", "service": "uav-recon-cryptosystem"})


@app.route('/api/simulate', methods=['POST'])
def simulate():
    try:
        req = request.get_json(silent=True) or {}
        target = req.get('target', 'airfield_552')
        coding_type = req.get('coding', 'conv')
        snr_db = float(req.get('snr', 8.0))
        topology = req.get('topology', '3x3')

        # Parse topology (e.g. "3x3" -> 3 clusters, 3 relays)
        if 'x' in topology:
            parts = topology.split('x')
            num_clusters = max(1, int(parts[0]))
            num_relays = max(1, int(parts[1]))
        else:
            num_clusters, num_relays = 1, 1

        # 32x32 for fast web responses on Render free tier
        res = 32
        seed_map = {'airfield_552': 552, 'hangar_550': 550, 'runway_17': 17}
        target_seed = seed_map.get(target, 552)

        plain_arr = generate_aerial_recon_image(res, res, filename=f"cache_{target_seed}.png")

        # 1. Encryption
        t0 = time.time()
        crypto = DualLayerCryptosystem(seed1=1234, seed3=3456, seed4=4567, use_table4_sbox=True)
        enc_arr, orig_shape = crypto.encrypt_image(plain_arr)
        t_enc = time.time() - t0

        # 2. Channel Coding & Modulation
        cipher_bits = crypto.bytes_to_bits(enc_arr)
        mod = BPSKModulator()

        if coding_type == 'ldpc':
            ldpc = IrregularLDPCCodec(n=1200, k=600, max_iter=10)
            rem = len(cipher_bits) % ldpc.k
            pad_len = (ldpc.k - rem) if rem != 0 else 0
            padded_bits = np.pad(cipher_bits, (0, pad_len), 'constant')
            n_blocks = len(padded_bits) // ldpc.k

            coded_blocks = [ldpc.encode(padded_bits[b * ldpc.k:(b + 1) * ldpc.k]) for b in range(n_blocks)]
            tx_symbols = mod.modulate(np.concatenate(coded_blocks))
        else:
            conv = ConvolutionalCodec()
            coded_bits = conv.encode(cipher_bits)
            tx_symbols = mod.modulate(coded_bits)

        # 3. UAV Multi-Hop Channel
        fanet = UAVRelayNetwork(num_clusters=num_clusters, drones_per_cluster=num_relays)
        if num_clusters == 1 and num_relays == 1:
            rx_symbols = fanet.transmit_los(tx_symbols, snr_db)
        else:
            rx_symbols = fanet.transmit_df_relays(tx_symbols, snr_db=snr_db, active_relays=num_relays)

        # 4. Decoding
        if coding_type == 'ldpc':
            rx_blocks = rx_symbols.reshape((n_blocks, ldpc.n))
            dec_blocks = []
            noise_var = 1.0 / (10.0 ** (snr_db / 10.0))
            for b in range(n_blocks):
                llrs = mod.demodulate_soft_llr(rx_blocks[b], noise_var)
                dec_block, _ = ldpc.decode_bp(llrs)
                dec_blocks.append(dec_block)
            dec_bits = np.concatenate(dec_blocks)[:len(cipher_bits)]
        else:
            dec_bits = conv.decode_soft(rx_symbols, orig_length=len(cipher_bits))

        bit_errs = int(np.sum(cipher_bits != dec_bits))
        ber = float(bit_errs / len(cipher_bits))

        # 5. Decryption
        rx_bytes = crypto.bits_to_bytes(dec_bits)
        rx_enc_arr = rx_bytes[:enc_arr.size].reshape(orig_shape)
        restored_arr = crypto.decrypt_image(rx_enc_arr, orig_shape)

        # 6. Metrics
        metrics = evaluate_image_security(plain_arr, enc_arr)
        ssim_val = compute_ssim(plain_arr, restored_arr)

        # 7. Generate DFT Figure
        dft_plain = compute_dft_spectrum(plain_arr)
        dft_enc = compute_dft_spectrum(enc_arr)

        fig, axes = plt.subplots(1, 2, figsize=(6, 3), facecolor='#020617')
        axes[0].imshow(dft_plain, cmap='inferno')
        axes[0].set_title("Plain Spectrum (Edges)", color='white', fontsize=8)
        axes[0].axis('off')

        axes[1].imshow(dft_enc, cmap='inferno')
        axes[1].set_title("Encrypted Spectrum (White Noise)", color='white', fontsize=8)
        axes[1].axis('off')

        dft_b64 = fig_to_base64_png(fig)

        return jsonify({
            "status": "success",
            "images": {
                "plain": arr_to_base64_png(plain_arr),
                "encrypted": arr_to_base64_png(enc_arr),
                "restored": arr_to_base64_png(restored_arr),
                "dft": dft_b64
            },
            "metrics": {
                "ssim": float(ssim_val),
                "mse": float(metrics['MSE']),
                "psnr": float(metrics['PSNR']),
                "entropy_plain": float(metrics['Entropy_Plain']),
                "entropy_enc": float(metrics['Entropy_Encrypted']),
                "corr_h": float(metrics['CC_Encrypted']['H']),
                "corr_v": float(metrics['CC_Encrypted']['V']),
                "corr_d": float(metrics['CC_Encrypted']['D']),
                "ber": float(ber),
                "encryption_time": float(t_enc)
            }
        })
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
