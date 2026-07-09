"""
Heart Particle + Hand Gesture
===============================
Logo/gambar hati diubah jadi ribuan partikel yang:
  - MENYATU membentuk hati saat tangan MENGEPAL (fist),
  - MEMBUBAR (scatter) saat tangan TERBUKA,
  - posisinya (saat menyatu) MENGIKUTI posisi tangan di layar.

Instalasi:
    pip install opencv-python mediapipe numpy pillow pygame

Jalankan:
    python heart_particle_hand.py

PENTING:
    Taruh file gambar hati (PNG, background transparan) satu folder dengan
    skrip ini, lalu sesuaikan IMAGE_PATH di bawah.

Kontrol:
    ESC / q  -> keluar (dari jendela kamera ATAU jendela partikel)
"""

import sys
import time
import numpy as np
import cv2
import mediapipe as mp
import pygame
from PIL import Image

# ------------------------------------------------------------------
# KONFIGURASI
# ------------------------------------------------------------------
IMAGE_PATH = "heart_deco.png"   # <-- ganti sesuai nama file gambar hati kamu

CAM_INDEX = 0
CAM_W, CAM_H = 640, 480

WIN_W, WIN_H = 800, 800
MAX_PARTICLES = 5000
SAMPLE_RESIZE = 260
PARTICLE_RADIUS = 2

LERP_SPEED = 0.10          # kecepatan interpolasi posisi partikel
HAND_MOVE_SMOOTH = 0.20    # smoothing posisi tangan
SHIMMER_AMOUNT = 0.5       # getaran halus saat sudah menyatu

FINGER_TIP_IDS = [8, 12, 16, 20]   # telunjuk, tengah, manis, kelingking
FINGER_PIP_IDS = [6, 10, 14, 18]


# ------------------------------------------------------------------
# EKSTRAKSI PARTIKEL DARI GAMBAR HATI
# ------------------------------------------------------------------
def load_heart_particles(path):
    img = Image.open(path).convert("RGBA")
    img = img.resize((SAMPLE_RESIZE, SAMPLE_RESIZE), Image.LANCZOS)
    arr = np.array(img)

    mask = arr[:, :, 3] > 128
    ys, xs = np.where(mask)
    if len(xs) == 0:
        raise ValueError("Tidak ada piksel terdeteksi. Cek gambar/alpha channel.")

    colors = arr[ys, xs, :3].astype(np.float32) / 255.0
    if len(xs) > MAX_PARTICLES:
        idx = np.random.choice(len(xs), MAX_PARTICLES, replace=False)
        xs, ys, colors = xs[idx], ys[idx], colors[idx]

    h, w = arr.shape[:2]
    # posisi relatif terhadap PUSAT gambar (bukan pojok), supaya gampang di-translate
    cx, cy = w / 2.0, h / 2.0
    scale = min(WIN_W, WIN_H) * 0.55 / max(w, h)
    rel_x = (xs - cx) * scale
    rel_y = (ys - cy) * scale
    rel_pos = np.stack([rel_x, rel_y], axis=1).astype(np.float32)

    return rel_pos, colors


def random_scatter_positions(n):
    pos = np.random.rand(n, 2).astype(np.float32)
    pos[:, 0] = pos[:, 0] * WIN_W
    pos[:, 1] = pos[:, 1] * WIN_H
    return pos


# ------------------------------------------------------------------
# GESTURE: hitung jari terbuka
# ------------------------------------------------------------------
def count_extended_fingers(hand_landmarks):
    count = 0
    for tip_id, pip_id in zip(FINGER_TIP_IDS, FINGER_PIP_IDS):
        tip_y = hand_landmarks.landmark[tip_id].y
        pip_y = hand_landmarks.landmark[pip_id].y
        if tip_y < pip_y - 0.02:
            count += 1
    return count


# ------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------
def main():
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        max_num_hands=1,
        model_complexity=0,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
    if not cap.isOpened():
        print("Tidak bisa membuka webcam.")
        return

    print("Memuat & mengekstrak partikel dari gambar hati...")
    rel_pos, colors = load_heart_particles(IMAGE_PATH)
    n = len(rel_pos)
    colors_255 = (colors * 255).astype(np.uint8)
    print(f"Jumlah partikel: {n}")

    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("Heart Particle - Hand Gesture")
    clock = pygame.time.Clock()

    scattered_pos = random_scatter_positions(n)
    current_pos = scattered_pos.copy()

    hand_x_smooth, hand_y_smooth = WIN_W / 2, WIN_H / 2
    center_x, center_y = WIN_W / 2, WIN_H / 2  # default kalau tangan belum terdeteksi

    running = True
    is_assembled_state = False  # untuk shimmer effect

    while running:
        # --- 1. Baca kamera & hand tracking ---
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        gesture_fist = False
        hand_detected = False

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            finger_count = count_extended_fingers(hand_landmarks)
            gesture_fist = finger_count <= 1   # anggap mengepal kalau <=1 jari terbuka
            hand_detected = True

            wrist = hand_landmarks.landmark[0]
            target_cx = wrist.x * WIN_W
            target_cy = wrist.y * WIN_H
            hand_x_smooth += (target_cx - hand_x_smooth) * HAND_MOVE_SMOOTH
            hand_y_smooth += (target_cy - hand_y_smooth) * HAND_MOVE_SMOOTH

            label = "MENGEPAL -> Hati menyatu" if gesture_fist else "TERBUKA -> Membubar"
            cv2.putText(frame, f"{label} (jari: {finger_count})",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow("Kamera - Hand Tracking", frame)
        cam_key = cv2.waitKey(1) & 0xFF
        if cam_key in (ord("q"), 27):
            running = False

        # --- 2. Event pygame ---
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_q):
                running = False

        # --- 3. Tentukan goal posisi tiap partikel ---
        if hand_detected and gesture_fist:
            goal_pos = rel_pos + np.array([hand_x_smooth, hand_y_smooth], dtype=np.float32)
            is_assembled_state = True
        elif hand_detected and not gesture_fist:
            goal_pos = scattered_pos
            is_assembled_state = False
        else:
            # tidak ada tangan terdeteksi -> hati diam menyatu di tengah
            goal_pos = rel_pos + np.array([center_x, center_y], dtype=np.float32)
            is_assembled_state = True

        current_pos += (goal_pos - current_pos) * LERP_SPEED
        if is_assembled_state:
            current_pos += (np.random.rand(n, 2).astype(np.float32) - 0.5) * SHIMMER_AMOUNT
        else:
            # sedikit acak ulang target scatter supaya partikel terus "melayang" saat membubar
            scattered_pos += (np.random.rand(n, 2).astype(np.float32) - 0.5) * 1.5
            scattered_pos[:, 0] = np.clip(scattered_pos[:, 0], 0, WIN_W)
            scattered_pos[:, 1] = np.clip(scattered_pos[:, 1], 0, WIN_H)

        # --- 4. Render (vektor/numpy) ---
        pixel_buffer = np.full((WIN_W, WIN_H, 3), (8, 5, 10), dtype=np.uint8)
        xi = current_pos[:, 0].astype(np.int32)
        yi = current_pos[:, 1].astype(np.int32)
        valid = (xi >= 0) & (xi < WIN_W) & (yi >= 0) & (yi < WIN_H)
        xi_v, yi_v, col_v = xi[valid], yi[valid], colors_255[valid]

        for dx in range(-PARTICLE_RADIUS, PARTICLE_RADIUS + 1):
            for dy in range(-PARTICLE_RADIUS, PARTICLE_RADIUS + 1):
                xx, yy = xi_v + dx, yi_v + dy
                m = (xx >= 0) & (xx < WIN_W) & (yy >= 0) & (yy < WIN_H)
                pixel_buffer[xx[m], yy[m]] = col_v[m]

        pygame.surfarray.blit_array(screen, pixel_buffer)
        pygame.display.flip()
        clock.tick(60)

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
