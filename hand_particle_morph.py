"""
Hand-Controlled 3D Particle Morph
==================================
Awan partikel 3D yang:
  - berpindah posisi mengikuti posisi tangan (webcam),
  - berubah BENTUK (morph) sesuai jumlah jari yang terbuka (gesture),
  - berputar otomatis (auto-rotate),
  - punya efek "glow" lewat additive blending.

Bentuk yang tersedia (ganti dengan gesture):
    0 jari terbuka (kepalan / fist) -> Galaxy / Nebula menyebar
    1 jari terbuka                  -> Bola api / Sun (core padat + corona)
    2 jari terbuka                  -> Hati (Heart)
    3-4 jari terbuka                -> Bola nebula padat (tight sphere)

Instalasi:
    pip install opencv-python mediapipe numpy pygame PyOpenGL PyOpenGL_accelerate

Jalankan:
    python hand_particle_morph.py

Kontrol:
    ESC / q  -> keluar (dari jendela kamera ATAU jendela OpenGL)
"""

import sys
import time
import os
import urllib.request
import numpy as np
import cv2
from mediapipe import Image, ImageFormat
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core import base_options as base_options_module

import pygame
from pygame.locals import DOUBLEBUF, OPENGL, QUIT, KEYDOWN, K_ESCAPE, K_q
from OpenGL.GL import *
from OpenGL.GLU import gluPerspective

# ------------------------------------------------------------------
# KONFIGURASI
# ------------------------------------------------------------------
CAM_INDEX = 0
CAM_W, CAM_H = 640, 480
GL_W, GL_H = 800, 800

N_PARTICLES = 2200
LERP_SPEED = 0.08          # kecepatan interpolasi morph antar bentuk (0-1)
BASE_ROTATION_SPEED = 0.4  # derajat per frame, auto-rotate
HAND_MOVE_SMOOTH = 0.25    # smoothing posisi tangan

FINGER_TIP_IDS = [8, 12, 16, 20]   # telunjuk, tengah, manis, kelingking
FINGER_PIP_IDS = [6, 10, 14, 18]

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_FILE = "hand_landmarker.task"


def download_model_if_needed():
    """Download hand_landmarker.task model jika belum ada."""
    if os.path.exists(MODEL_FILE):
        return MODEL_FILE
    
    print(f"Downloading {MODEL_FILE}... (this may take a moment)")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)
        print(f"✓ Model downloaded successfully!")
        return MODEL_FILE
    except Exception as e:
        print(f"✗ Error downloading model: {e}")
        print(f"Please manually download from: {MODEL_URL}")
        print(f"And place it in: {os.getcwd()}")
        return None


# ------------------------------------------------------------------
# GENERATOR BENTUK PARTIKEL -> masing-masing return (pos[N,3], color[N,4])
# ------------------------------------------------------------------
def shape_galaxy(n):
    """Nebula/galaxy menyebar berbentuk piringan spiral tipis."""
    r = np.sqrt(np.random.rand(n)) * 4.5
    arm_noise = np.random.randn(n) * 0.35
    theta = r * 1.4 + arm_noise
    x = r * np.cos(theta)
    z = r * np.sin(theta)
    y = np.random.randn(n) * 0.25
    pos = np.stack([x, y, z], axis=1).astype(np.float32)

    brightness = np.clip(1.2 - r / 4.5, 0.15, 1.0)
    color = np.zeros((n, 4), dtype=np.float32)
    color[:, 0] = 0.4 * brightness
    color[:, 1] = 0.7 * brightness
    color[:, 2] = 1.0 * brightness
    color[:, 3] = brightness
    return pos, color


def shape_star(n):
    """Bola api / matahari: core padat + corona jarang di luar."""
    n_core = int(n * 0.75)
    n_corona = n - n_core

    core_r = 0.9 * np.cbrt(np.random.rand(n_core))
    core_dir = np.random.randn(n_core, 3)
    core_dir /= np.linalg.norm(core_dir, axis=1, keepdims=True) + 1e-6
    core_pos = core_dir * core_r[:, None]

    corona_r = 1.2 + np.random.rand(n_corona) * 2.2
    corona_dir = np.random.randn(n_corona, 3)
    corona_dir /= np.linalg.norm(corona_dir, axis=1, keepdims=True) + 1e-6
    corona_pos = corona_dir * corona_r[:, None]

    pos = np.concatenate([core_pos, corona_pos], axis=0).astype(np.float32)

    color = np.zeros((n, 4), dtype=np.float32)
    color[:n_core, 0] = 1.0
    color[:n_core, 1] = 0.55 + np.random.rand(n_core) * 0.3
    color[:n_core, 2] = 0.05
    color[:n_core, 3] = 1.0

    corona_fade = np.clip(1.4 - corona_r / 3.4, 0.05, 1.0)
    color[n_core:, 0] = 1.0 * corona_fade
    color[n_core:, 1] = 0.35 * corona_fade
    color[n_core:, 2] = 0.05
    color[n_core:, 3] = corona_fade
    return pos, color


def shape_heart(n):
    """Bentuk hati dari kurva parametrik, sedikit jitter agar terlihat seperti partikel."""
    t = np.random.rand(n) * 2 * np.pi
    x = 16 * np.sin(t) ** 3
    y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
    x /= 8.0
    y /= 8.0
    jitter = 0.12
    x += np.random.randn(n) * jitter
    y += np.random.randn(n) * jitter
    z = np.random.randn(n) * jitter * 1.5
    pos = np.stack([x, y, z], axis=1).astype(np.float32)

    color = np.zeros((n, 4), dtype=np.float32)
    color[:, 0] = 1.0
    color[:, 1] = 0.08 + np.random.rand(n) * 0.1
    color[:, 2] = 0.25 + np.random.rand(n) * 0.15
    color[:, 3] = 1.0
    return pos, color


def shape_nebula_ball(n):
    """Bola nebula padat, mirip galaxy tapi lebih rapat & bulat (mode 'zoom in')."""
    r = np.abs(np.random.randn(n)) * 1.1
    d = np.random.randn(n, 3)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-6
    pos = (d * r[:, None]).astype(np.float32)

    brightness = np.clip(1.3 - r / 2.2, 0.2, 1.0)
    color = np.zeros((n, 4), dtype=np.float32)
    color[:, 0] = 0.5 * brightness
    color[:, 1] = 0.75 * brightness
    color[:, 2] = 1.0 * brightness
    color[:, 3] = brightness
    return pos, color


SHAPES = [shape_galaxy, shape_star, shape_heart, shape_nebula_ball]
SHAPE_CACHE = [s(N_PARTICLES) for s in SHAPES]  # precompute target pos/color per bentuk


# ------------------------------------------------------------------
# DETEKSI GESTURE (jumlah jari terbuka) DARI MEDIAPIPE
# ------------------------------------------------------------------
def count_extended_fingers(hand_landmarks):
    count = 0
    for tip_id, pip_id in zip(FINGER_TIP_IDS, FINGER_PIP_IDS):
        tip_y = hand_landmarks[tip_id].y
        pip_y = hand_landmarks[pip_id].y
        if tip_y < pip_y - 0.02:  # tip di atas pip -> jari terbuka
            count += 1
    return count  # 0..4


def mode_from_count(count):
    if count <= 0:
        return 0   # galaxy
    elif count == 1:
        return 1   # star
    elif count == 2:
        return 2   # heart
    else:
        return 3   # nebula ball


# ------------------------------------------------------------------
# SETUP OPENGL
# ------------------------------------------------------------------
def init_opengl():
    pygame.init()
    pygame.display.set_mode((GL_W, GL_H), DOUBLEBUF | OPENGL)
    pygame.display.set_caption("Hand Particle Morph - 3D")

    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluPerspective(45, GL_W / GL_H, 0.1, 100.0)

    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()

    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE)   # additive glow
    glDisable(GL_DEPTH_TEST)
    glEnable(GL_POINT_SMOOTH)
    glPointSize(3.0)
    glClearColor(0.0, 0.0, 0.0, 1.0)


def draw_particles(positions, colors):
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

    glEnableClientState(GL_VERTEX_ARRAY)
    glEnableClientState(GL_COLOR_ARRAY)
    glVertexPointer(3, GL_FLOAT, 0, positions)
    glColorPointer(4, GL_FLOAT, 0, colors)
    glDrawArrays(GL_POINTS, 0, len(positions))
    glDisableClientState(GL_VERTEX_ARRAY)
    glDisableClientState(GL_COLOR_ARRAY)


# ------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------
def main():
    # Download model jika belum ada
    model_path = download_model_if_needed()
    if not model_path:
        print("Cannot proceed without model. Exiting.")
        return
    
    # Setup HandLandmarker dari mediapipe tasks
    base_options = base_options_module.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
    detector = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
    if not cap.isOpened():
        print("Tidak bisa membuka webcam.")
        return

    init_opengl()

    current_pos, current_color = SHAPE_CACHE[0][0].copy(), SHAPE_CACHE[0][1].copy()
    target_mode = 0

    rotation_angle = 0.0
    hand_x_smooth, hand_y_smooth = 0.0, 0.0
    translate_z = -12.0

    clock = pygame.time.Clock()
    running = True

    while running:
        # --- 1. Baca kamera & proses hand tracking ---
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Convert ke mediapipe Image format
        mp_image = Image(image_format=ImageFormat.SRGB, data=rgb)
        results = detector.detect(mp_image)

        hand_detected = False
        if results.hand_landmarks and len(results.hand_landmarks) > 0:
            hand_landmarks = results.hand_landmarks[0]
            
            # Draw landmarks (simple circles instead of complex drawing)
            for landmark in hand_landmarks:
                x = int(landmark.x * rgb.shape[1])
                y = int(landmark.y * rgb.shape[0])
                cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

            finger_count = count_extended_fingers(hand_landmarks)
            target_mode = mode_from_count(finger_count)

            wrist = hand_landmarks[0]
            # Mapping posisi tangan (0..1) -> offset OpenGL (-4..4 / 3..-3)
            target_hand_x = (wrist.x - 0.5) * 8.0
            target_hand_y = (0.5 - wrist.y) * 6.0
            hand_x_smooth += (target_hand_x - hand_x_smooth) * HAND_MOVE_SMOOTH
            hand_y_smooth += (target_hand_y - hand_y_smooth) * HAND_MOVE_SMOOTH
            hand_detected = True

            cv2.putText(frame, f"Jari terbuka: {finger_count} -> mode {target_mode}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow("Kamera - Hand Tracking", frame)
        cam_key = cv2.waitKey(1) & 0xFF
        if cam_key in (ord("q"), 27):
            running = False

        # --- 2. Event pygame/OpenGL ---
        for event in pygame.event.get():
            if event.type == QUIT:
                running = False
            elif event.type == KEYDOWN and event.key in (K_ESCAPE, K_q):
                running = False

        # --- 3. Morph (lerp) menuju target shape ---
        target_pos, target_color = SHAPE_CACHE[target_mode]
        current_pos += (target_pos - current_pos) * LERP_SPEED
        current_color += (target_color - current_color) * LERP_SPEED

        # --- 4. Render 3D ---
        rotation_angle += BASE_ROTATION_SPEED
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        glTranslatef(hand_x_smooth, hand_y_smooth, translate_z)
        glRotatef(rotation_angle, 0.0, 1.0, 0.0)
        glRotatef(15, 1.0, 0.0, 0.0)

        draw_particles(current_pos, current_color)
        pygame.display.flip()

        clock.tick(60)

    cap.release()
    cv2.destroyAllWindows()
    detector = None
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
