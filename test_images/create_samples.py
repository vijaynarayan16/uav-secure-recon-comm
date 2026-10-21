"""
Generates synthetic military reconnaissance images matching the characteristics
of the MAR20 dataset (aerial military airfield with aircraft, hangars, and runways)
and standard test images for cryptographic & communication evaluation.
"""

import os
from typing import Tuple
import numpy as np
from PIL import Image, ImageDraw


def generate_aerial_recon_image(width: int = 256, height: int = 256, filename: str = "recon_sample_552.png") -> np.ndarray:
    """
    Generate a synthetic aerial reconnaissance military airfield image
    depicting runway, taxiways, hangars, and military aircraft (similar to image 552).
    """
    # Create RGB canvas with terrain background
    img = Image.new("RGB", (width, height), color=(110, 125, 95))  # Greenish-brown terrain
    draw = ImageDraw.Draw(img)

    # 1. Main Runway (Dark asphalt)
    runway_w = int(width * 0.18)
    runway_x0 = int(width * 0.40)
    draw.rectangle([runway_x0, 0, runway_x0 + runway_w, height], fill=(65, 68, 72))

    # Runway center dashed markings
    dash_w = int(width * 0.02)
    dash_len = int(height * 0.08)
    dash_gap = int(height * 0.05)
    dash_x = runway_x0 + (runway_w - dash_w) // 2
    for y in range(10, height, dash_len + dash_gap):
        draw.rectangle([dash_x, y, dash_x + dash_w, min(height, y + dash_len)], fill=(230, 230, 230))

    # 2. Taxiway / Tarmac apron
    apron_x = int(width * 0.10)
    apron_w = int(width * 0.25)
    draw.rectangle([apron_x, int(height * 0.2), apron_x + apron_w, int(height * 0.8)], fill=(85, 88, 92))

    # Connecting taxiway
    draw.rectangle([apron_x + apron_w, int(height * 0.45), runway_x0, int(height * 0.55)], fill=(80, 82, 85))

    # 3. Aircraft Hangars (Rectangular structures with roofs)
    hangar_w = int(width * 0.12)
    hangar_h = int(height * 0.10)
    for hy in [int(height * 0.25), int(height * 0.60)]:
        draw.rectangle([apron_x - hangar_w - 5, hy, apron_x - 5, hy + hangar_h], fill=(160, 165, 170), outline=(50, 50, 50))

    # 4. Military Aircraft on Apron (Delta wings, fuselage, tail)
    def draw_aircraft(cx, cy, scale=1.0):
        s = int(width * 0.05 * scale)
        # Fuselage
        draw.line([cx, cy - s, cx, cy + s], fill=(210, 215, 220), width=max(2, s // 4))
        # Main Wings (Delta)
        draw.polygon([(cx, cy - s // 3), (cx - s, cy + s // 2), (cx + s, cy + s // 2)], fill=(180, 185, 190))
        # Tail wings
        draw.polygon([(cx, cy + s // 2), (cx - s // 2, cy + s), (cx + s // 2, cy + s)], fill=(160, 165, 170))
        # Cockpit canopy
        draw.ellipse([cx - 2, cy - s // 2, cx + 2, cy - s // 4], fill=(30, 40, 50))

    # Park 3 aircraft
    plane_x = apron_x + apron_w // 2
    draw_aircraft(plane_x, int(height * 0.32), scale=1.0)
    draw_aircraft(plane_x, int(height * 0.50), scale=1.0)
    draw_aircraft(plane_x, int(height * 0.68), scale=1.0)

    # 5. Add realistic aerial sensor noise and texture
    arr = np.array(img, dtype=np.int16)
    noise = np.random.normal(0, 5, arr.shape).astype(np.int16)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)

    final_img = Image.fromarray(arr)

    # Save to disk
    os.makedirs(os.path.dirname(filename) or '.', exist_ok=True)
    final_img.save(filename)
    return arr


if __name__ == "__main__":
    out_path = os.path.join(os.path.dirname(__file__), "recon_552_256x256.png")
    img_arr = generate_aerial_recon_image(256, 256, out_path)
    print(f"Generated sample reconnaissance image at: {out_path} with shape {img_arr.shape}")
