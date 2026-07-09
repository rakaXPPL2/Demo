"""
Logo Particle Assemble/Explode Animation
=========================================
Mengubah logo (PNG dengan background transparan) menjadi ribuan partikel
kecil yang membubarkan diri (explode/scatter) lalu menyusun ulang diri
membentuk logo tersebut (assemble) secara berulang (loop).

Instalasi:
    pip install pygame numpy pillow

Jalankan:
    python logo_particle_effect.py

PENTING:
    Taruh file gambar logo (PNG, sebaiknya background transparan) satu folder
    dengan skrip ini, lalu sesuaikan variabel IMAGE_PATH di bawah sesuai nama
    filenya. Kalau backgroundnya TIDAK transparan (misal putih/JPG), ubah
    USE_ALPHA = False dan atur BG_COLOR_TO_REMOVE sesuai warna background.

Kontrol:
    ESC / q        -> keluar
    SPASI          -> paksa scatter/assemble manual (toggle)
"""

import sys
import time
import numpy as np
import pygame
from PIL import Image

# ------------------------------------------------------------------
# KONFIGURASI
# ------------------------------------------------------------------
IMAGE_PATH = "abstract_keys.jpg"     # <-- gambar kunci-kunci warna-warni

USE_ALPHA = False                    # gambar JPEG, background hitam (bukan transparan)
BG_COLOR_TO_REMOVE = (0, 0, 0)       # buang piksel hitam (background)
BG_COLOR_TOLERANCE = 30

WIN_W, WIN_H = 800, 800
MAX_PARTICLES = 6000        # makin besar = makin detail tapi makin berat
SAMPLE_RESIZE = 260         # resolusi sampling gambar (persegi), makin besar makin detail

PARTICLE_RADIUS = 2

STATE_DURATIONS = {         # dalam detik
    "forming": 2.0,
    "holding": 2.5,
    "scattering": 1.6,
    "scattered_hold": 1.0,
}
LERP_SPEED = 0.09
SHIMMER_AMOUNT = 0.6        # getaran halus saat "holding"


# ------------------------------------------------------------------
# EKSTRAKSI PARTIKEL DARI GAMBAR
# ------------------------------------------------------------------
def load_particles_from_image(path):
    img = Image.open(path).convert("RGBA")
    img = img.resize((SAMPLE_RESIZE, SAMPLE_RESIZE), Image.LANCZOS)
    arr = np.array(img)  # (H, W, 4)

    if USE_ALPHA:
        mask = arr[:, :, 3] > 128
    else:
        diff = np.abs(arr[:, :, :3].astype(int) - np.array(BG_COLOR_TO_REMOVE))
        mask = np.any(diff > BG_COLOR_TOLERANCE, axis=2)

    ys, xs = np.where(mask)
    if len(xs) == 0:
        raise ValueError("Tidak ada piksel yang terdeteksi sebagai bagian logo. "
                          "Cek USE_ALPHA / BG_COLOR_TO_REMOVE.")

    colors = arr[ys, xs, :3].astype(np.float32) / 255.0

    if len(xs) > MAX_PARTICLES:
        idx = np.random.choice(len(xs), MAX_PARTICLES, replace=False)
        xs, ys, colors = xs[idx], ys[idx], colors[idx]

    h, w = arr.shape[:2]
    # skala & posisikan di tengah window, dengan margin
    margin = 60
    scale = min((WIN_W - 2 * margin) / w, (WIN_H - 2 * margin) / h)
    offset_x = (WIN_W - w * scale) / 2
    offset_y = (WIN_H - h * scale) / 2

    target_x = xs * scale + offset_x
    target_y = ys * scale + offset_y
    target_pos = np.stack([target_x, target_y], axis=1).astype(np.float32)

    return target_pos, colors


def random_scatter_positions(n):
    """Titik acak tersebar di seluruh window (untuk state 'scattered')."""
    pos = np.random.rand(n, 2).astype(np.float32)
    pos[:, 0] *= WIN_W
    pos[:, 1] *= WIN_H
    return pos


# ------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------
def main():
    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("Abstract Keys Particle Effect")
    clock = pygame.time.Clock()

    print("Memuat & mengekstrak partikel dari gambar...")
    target_pos, colors = load_particles_from_image(IMAGE_PATH)
    n = len(target_pos)
    print(f"Jumlah partikel: {n}")

    colors_255 = (colors * 255).astype(np.uint8)

    scattered_pos = random_scatter_positions(n)
    current_pos = scattered_pos.copy()   # mulai dari kondisi berantakan

    # state machine: forming -> holding -> scattering -> scattered_hold -> forming ...
    state = "forming"
    state_start_time = time.time()
    goal_pos = target_pos

    running = True
    while running:
        now = time.time()
        elapsed = now - state_start_time

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_SPACE:
                    # toggle manual antara forming & scattering
                    if state in ("forming", "holding"):
                        state = "scattering"
                        goal_pos = scattered_pos
                    else:
                        state = "forming"
                        goal_pos = target_pos
                    state_start_time = now

        # --- transisi antar state otomatis ---
        if state == "forming" and elapsed > STATE_DURATIONS["forming"]:
            state = "holding"
            state_start_time = now
        elif state == "holding" and elapsed > STATE_DURATIONS["holding"]:
            state = "scattering"
            goal_pos = scattered_pos
            state_start_time = now
        elif state == "scattering" and elapsed > STATE_DURATIONS["scattering"]:
            state = "scattered_hold"
            state_start_time = now
        elif state == "scattered_hold" and elapsed > STATE_DURATIONS["scattered_hold"]:
            state = "forming"
            goal_pos = target_pos
            # acak ulang posisi scatter berikutnya biar tidak monoton
            scattered_pos[:] = random_scatter_positions(n)
            state_start_time = now

        # --- update posisi (lerp menuju goal) ---
        current_pos += (goal_pos - current_pos) * LERP_SPEED

        # sedikit shimmer/getaran saat holding supaya tidak terlihat statis-kaku
        if state == "holding":
            current_pos += (np.random.rand(n, 2).astype(np.float32) - 0.5) * SHIMMER_AMOUNT

        # --- render (vektor/numpy, cepat walau ribuan partikel) ---
        pixel_buffer = np.full((WIN_W, WIN_H, 3), (5, 5, 12), dtype=np.uint8)

        xi = current_pos[:, 0].astype(np.int32)
        yi = current_pos[:, 1].astype(np.int32)
        valid = (xi >= 0) & (xi < WIN_W) & (yi >= 0) & (yi < WIN_H)
        xi_v, yi_v, col_v = xi[valid], yi[valid], colors_255[valid]

        # gambar blok kecil per partikel (radius) via beberapa assignment tervektor
        for dx in range(-PARTICLE_RADIUS, PARTICLE_RADIUS + 1):
            for dy in range(-PARTICLE_RADIUS, PARTICLE_RADIUS + 1):
                xx = xi_v + dx
                yy = yi_v + dy
                m = (xx >= 0) & (xx < WIN_W) & (yy >= 0) & (yy < WIN_H)
                pixel_buffer[xx[m], yy[m]] = col_v[m]

        pygame.surfarray.blit_array(screen, pixel_buffer)
        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
