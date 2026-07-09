import os
import cv2
import mediapipe as mp
import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *
from PIL import Image
import numpy as np
import math
import threading
import time

# ==========================================
# KONFIGURASI & INISIALISASI
# ==========================================
WIDTH, HEIGHT = 1000, 700
NUM_PARTICLES = 1500  

lock = threading.Lock()
shared_data = {
    "mode": 1,
    "target_x": 0.0,
    "target_y": 0.0,
    "target_z": -12.0,
    "frame": None,
    "running": True
}

# ==========================================
# GENERASI DATA BENTUK (PARTIKEL 3D)
# ==========================================
pos_space = np.random.uniform(-4.0, 4.0, (NUM_PARTICLES, 3))

# Mode 2: Saturnus (Bola Inti + Cincin)
pos_planet = np.zeros((NUM_PARTICLES, 3))
NUM_SPHERE = 700  
for i in range(NUM_SPHERE):
    phi = np.random.uniform(0, 2 * np.pi)
    costheta = np.random.uniform(-1, 1)
    theta = np.arccos(costheta)
    r = 1.3  
    pos_planet[i, 0] = r * np.sin(theta) * np.cos(phi)
    pos_planet[i, 1] = r * np.sin(theta) * np.sin(phi)
    pos_planet[i, 2] = r * np.cos(theta)

for i in range(NUM_SPHERE, NUM_PARTICLES):
    theta = np.random.uniform(0, 2 * np.pi)
    r = np.random.uniform(1.8, 3.8)  
    pos_planet[i, 0] = r * np.cos(theta)
    pos_planet[i, 1] = np.random.uniform(-0.05, 0.05)  
    pos_planet[i, 2] = r * np.sin(theta)

# Mode 3: Cinta heart image particles
# (digunakan untuk animasi peace)

# Mode 4: Bentuk Hati / Love
pos_heart = np.zeros((NUM_PARTICLES, 3))
for i in range(NUM_PARTICLES):
    t = np.random.uniform(-np.pi, np.pi)
    p = np.random.uniform(-np.pi, np.pi)
    
    x = 2.0 * (np.sin(t) ** 3)
    y = 2.0 * np.cos(t) - 0.7 * np.cos(2*t) - 0.3 * np.cos(3*t) - 0.1 * np.cos(4*t)
    z = np.sin(p) * 0.4  
    
    pos_heart[i, 0] = x * 0.85
    pos_heart[i, 1] = (y * 0.85) + 0.5  
    pos_heart[i, 2] = z

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CINTA_IMAGE_PATH = os.path.join(SCRIPT_DIR, "heart_deco.png")
if not os.path.exists(CINTA_IMAGE_PATH):
    CINTA_IMAGE_PATH = os.path.join(SCRIPT_DIR, "..", "heart_deco.png")

ABSTRACT_IMAGE_PATH = os.path.join(SCRIPT_DIR, "abstract_keys.jpg")
if not os.path.exists(ABSTRACT_IMAGE_PATH):
    ABSTRACT_IMAGE_PATH = os.path.join(SCRIPT_DIR, "..", "abstract_keys.jpg")


def load_cinta_particles(path, num_particles):
    img = Image.open(path).convert("RGBA")
    img = img.resize((260, 260), Image.LANCZOS)
    arr = np.array(img)

    mask = arr[:, :, 3] > 128
    ys, xs = np.where(mask)
    if len(xs) == 0:
        raise ValueError("Tidak ada piksel hati terdeteksi. Cek image dan alpha channel.")

    colors = arr[ys, xs, :3].astype(np.float32) / 255.0
    if len(xs) >= num_particles:
        idx = np.random.choice(len(xs), num_particles, replace=False)
    else:
        idx = np.random.choice(len(xs), num_particles, replace=True)

    xs = xs[idx]
    ys = ys[idx]
    colors = colors[idx]

    h, w = arr.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    scale = 0.018

    rel_x = (xs - cx) * scale
    rel_y = -(ys - cy) * scale
    rel_z = np.random.uniform(-0.18, 0.18, num_particles)
    pos = np.stack([rel_x, rel_y, rel_z], axis=-1).astype(np.float32)

    return pos, colors


def load_abstract_particles(path, num_particles):
    img = Image.open(path).convert("RGBA")
    img = img.resize((260, 260), Image.LANCZOS)
    arr = np.array(img)

    if arr.shape[2] == 4:
        mask = arr[:, :, 3] > 128
    else:
        mask = np.any(arr[:, :, :3] > 40, axis=2)

    ys, xs = np.where(mask)
    if len(xs) == 0:
        raise ValueError("Tidak ada piksel abstract terdeteksi. Cek file abstract_keys.jpg.")

    colors = arr[ys, xs, :3].astype(np.float32) / 255.0
    if len(xs) >= num_particles:
        idx = np.random.choice(len(xs), num_particles, replace=False)
    else:
        idx = np.random.choice(len(xs), num_particles, replace=True)

    xs = xs[idx]
    ys = ys[idx]
    colors = colors[idx]

    h, w = arr.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    scale = 0.023

    rel_x = (xs - cx) * scale
    rel_y = -(ys - cy) * scale
    rel_z = np.random.uniform(-0.18, 0.18, num_particles)
    pos = np.stack([rel_x, rel_y, rel_z], axis=-1).astype(np.float32)

    return pos, colors


def draw_text_on_screen(text, color, x, y, font):
    surf = font.render(text, True, color)
    text_width, text_height = surf.get_size()
    surf = pygame.transform.flip(surf, False, True)
    text_data = pygame.image.tostring(surf, "RGBA", True)

    glMatrixMode(GL_PROJECTION)
    glPushMatrix()
    glLoadIdentity()
    glOrtho(0, WIDTH, 0, HEIGHT, -1, 1)

    glMatrixMode(GL_MODELVIEW)
    glPushMatrix()
    glLoadIdentity()

    glDisable(GL_DEPTH_TEST)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
    glRasterPos2i(int(x - text_width / 2), int(y))
    glDrawPixels(text_width, text_height, GL_RGBA, GL_UNSIGNED_BYTE, text_data)
    glDisable(GL_BLEND)
    glEnable(GL_DEPTH_TEST)

    glPopMatrix()
    glMatrixMode(GL_PROJECTION)
    glPopMatrix()
    glMatrixMode(GL_MODELVIEW)


def make_shape_scatter_positions(base_pos, jitter=0.5, z_scale=0.8):
    pos = base_pos.copy()
    pos[:, :2] = pos[:, :2] + np.random.normal(0.0, jitter, (len(pos), 2)).astype(np.float32)
    pos[:, 2] = pos[:, 2] + np.random.uniform(-z_scale, z_scale, len(pos)).astype(np.float32)
    return pos


def random_cinta_scatter_positions(n):
    return make_shape_scatter_positions(pos_cinta, jitter=0.35, z_scale=0.8)


def random_abstract_scatter_positions(n):
    return make_shape_scatter_positions(pos_abstract, jitter=0.4, z_scale=0.8)

pos_cinta, colors_cinta = load_cinta_particles(CINTA_IMAGE_PATH, NUM_PARTICLES)
pos_cinta_scatter = random_cinta_scatter_positions(NUM_PARTICLES)
current_pos_cinta = np.copy(pos_cinta_scatter)
cinta_target_pos = np.copy(pos_cinta)
cinta_anim_state = "enter"  # enter, stay

pos_abstract, colors_abstract = load_abstract_particles(ABSTRACT_IMAGE_PATH, NUM_PARTICLES)
text_gray = np.clip(colors_abstract.mean(axis=0) * 255.0, 0, 255).astype(int)
abstract_text_color = (int(text_gray[0]), int(text_gray[1]), int(text_gray[2]))
pos_abstract_scatter = random_abstract_scatter_positions(NUM_PARTICLES)
current_pos_abstract = np.copy(pos_abstract_scatter)
abstract_anim_state = "enter"  # enter, stay

current_pos = np.copy(pos_space)
target_pos = np.copy(pos_space)

# ==========================================
# FUNGSI LOGIKA DETEKSI GESTUR
# ==========================================
def hitung_mode_gestur(hand_landmarks):
    tips = [8, 12, 16, 20]  
    pips = [6, 10, 14, 18]
    jari_berdiri = [hand_landmarks.landmark[t].y < hand_landmarks.landmark[p].y for t, p in zip(tips, pips)]
    
    if sum(jari_berdiri) == 0: 
        return 4  # Genggam -> Hati
    if jari_berdiri[0] and not any(jari_berdiri[1:]):
        return 2  # Telunjuk -> Saturnus
    if jari_berdiri[0] and jari_berdiri[1] and not jari_berdiri[2] and not jari_berdiri[3]:
        return 3  # Peace -> Hati berputar
    return 1  # Default -> Kosmos

# ==========================================
# THREAD BACKGROUND: PROSES KAMERA & AI
# ==========================================
def camera_thread_func():
    cap = cv2.VideoCapture(0)
    # Trik khusus macOS: pancing kamera agar memberikan prompt izin akses
    cv2.waitKey(500)
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 480)   
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
    
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)

    while shared_data["running"]:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        frame = cv2.flip(frame, 1)  
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        local_mode = 1
        local_x, local_y, local_z = 0.0, 0.0, -12.0

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp.solutions.drawing_utils.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                local_mode = hitung_mode_gestur(hand_landmarks)
                
                wrist = hand_landmarks.landmark[0]
                local_x = (wrist.x - 0.5) * 10.0 
                local_y = -(wrist.y - 0.5) * 7.0 
                
                pinky_mcp = hand_landmarks.landmark[17]
                distance = math.sqrt((wrist.x - pinky_mcp.x)**2 + (wrist.y - pinky_mcp.y)**2)
                local_z = -10.0 - (1.0 / (distance + 0.01)) * 0.2

        with lock:
            shared_data["mode"] = local_mode
            shared_data["target_x"] = local_x
            shared_data["target_y"] = local_y
            shared_data["target_z"] = local_z
            shared_data["frame"] = frame

    cap.release()

# Jalankan Thread Kamera terlebih dahulu
camera_thread = threading.Thread(target=camera_thread_func, daemon=True)
camera_thread.start()

# Berikan jeda 1 detik agar kamera macOS siap sebelum Pygame mengambil alih GUI utama
time.sleep(1.0)

# ==========================================
# MAIN THREAD: RENDERING GRAFIS 3D (Pygame diinisialisasi di sini)
# ==========================================
pygame.init()
pygame.font.init()
pygame.display.set_mode((WIDTH, HEIGHT), DOUBLEBUF | OPENGL)
pygame.display.set_caption("Space Gesture Controller - Mac Optimized")
font = pygame.font.SysFont("Arial", 40, bold=True)

glMatrixMode(GL_PROJECTION)
glLoadIdentity()
gluPerspective(45, (WIDTH / HEIGHT), 0.1, 50.0)
glMatrixMode(GL_MODELVIEW)
glEnable(GL_DEPTH_TEST)

clock = pygame.time.Clock()
rotation_angle = 0.0
hand_x, hand_y, hand_z = 0.0, 0.0, -12.0

display_mode = 1
while shared_data["running"]:
    pygame.event.pump()
    for event in pygame.event.get():
        if event.type == pygame.QUIT or (event.type == KEYDOWN and event.key == K_ESCAPE):
            shared_data["running"] = False

    with lock:
        desired_mode = shared_data["mode"]
        target_hand_x = shared_data["target_x"]
        target_hand_y = shared_data["target_y"]
        target_hand_z = shared_data["target_z"]
        frame = shared_data["frame"]

    if desired_mode != display_mode:
        if desired_mode == 1:
            abstract_anim_state = "enter"
            if display_mode == 2 or display_mode == 4:
                current_pos_abstract = np.copy(current_pos)
            elif display_mode == 3:
                current_pos_abstract = np.copy(current_pos_cinta)
            else:
                current_pos_abstract = np.copy(current_pos_abstract)
        elif desired_mode == 3:
            cinta_anim_state = "enter"
            if display_mode == 2 or display_mode == 4:
                current_pos_cinta = np.copy(current_pos)
            elif display_mode == 1:
                current_pos_cinta = np.copy(current_pos_abstract)
            else:
                current_pos_cinta = np.copy(current_pos_cinta)
            cinta_target_pos = np.copy(pos_cinta)
        elif desired_mode in [2, 4]:
            if display_mode == 1:
                current_pos = np.copy(current_pos_abstract)
            elif display_mode == 3:
                current_pos = np.copy(current_pos_cinta)
        display_mode = desired_mode

    if frame is not None:
        mode_labels = {
            1: "ABSTRACT (Terbuka)", 
            2: "SATURNUS 3D (Satu Jari)", 
            3: "HATI CINTA (Peace)", 
            4: "BENTUK HATI / LOVE (Kepal)"
        }
        cv2.putText(frame, f"MODE: {mode_labels[display_mode]}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        cv2.imshow("Hand Sensor Monitor", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            shared_data["running"] = False

    glClearColor(0.0, 0.0, 0.0, 1.0)
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    glLoadIdentity()

    hand_x += (target_hand_x - hand_x) * 0.25
    hand_y += (target_hand_y - hand_y) * 0.25
    hand_z += (target_hand_z - hand_z) * 0.25

    if display_mode == 1:
        if abstract_anim_state == "enter":
            current_pos_abstract += (pos_abstract - current_pos_abstract) * 0.20
            if np.mean(np.linalg.norm(pos_abstract - current_pos_abstract, axis=1)) < 0.03:
                abstract_anim_state = "stay"
                current_pos_abstract = np.copy(pos_abstract)
        elif abstract_anim_state == "stay":
            current_pos_abstract = np.copy(pos_abstract)
        rotation_angle += 1.5
    elif display_mode == 2:
        target_pos = pos_planet
        rotation_angle += 2.0 
        current_pos += (target_pos - current_pos) * 0.15
    elif display_mode == 3:
        if cinta_anim_state == "enter":
            current_pos_cinta += (cinta_target_pos - current_pos_cinta) * 0.20
            if np.mean(np.linalg.norm(cinta_target_pos - current_pos_cinta, axis=1)) < 0.04:
                cinta_anim_state = "stay"
                current_pos_cinta = np.copy(pos_cinta)
        elif cinta_anim_state == "stay":
            current_pos_cinta = np.copy(pos_cinta)
        rotation_angle += 1.5
    elif display_mode == 4:
        target_pos = pos_heart
        rotation_angle += 1.5  
        current_pos += (target_pos - current_pos) * 0.15

    if display_mode in [2, 3, 4]:
        glTranslatef(hand_x, hand_y, hand_z)
        if display_mode == 2:
            glRotatef(25, 1.0, 0.0, 0.5)
    else:
        glTranslatef(0.0, 0.0, -12.0)
    
    glRotatef(rotation_angle, 0.0, 1.0, 0.0)

    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glPointSize(4.5)  
    
    glBegin(GL_POINTS)
    for i in range(NUM_PARTICLES):
        if display_mode == 1:
            r, g, b = colors_abstract[i]
            glColor4f(r, g, b, 0.95)
            glVertex3f(current_pos_abstract[i, 0], current_pos_abstract[i, 1], current_pos_abstract[i, 2])
        elif display_mode == 3:
            r, g, b = colors_cinta[i]
            glColor4f(r, g, b, 0.95)
            glVertex3f(current_pos_cinta[i, 0], current_pos_cinta[i, 1], current_pos_cinta[i, 2])
        elif display_mode == 4:
            glColor4f(1.0, 0.1, 0.4, 0.95) 
            glVertex3f(current_pos[i, 0], current_pos[i, 1], current_pos[i, 2])
        elif display_mode == 2 and i >= NUM_SPHERE:
            glColor4f(1.0, 0.7, 0.3, 0.6)  
            glVertex3f(current_pos[i, 0], current_pos[i, 1], current_pos[i, 2])
        elif display_mode == 2 and i < NUM_SPHERE:
            glColor4f(1.0, 0.5, 0.0, 0.85) 
            glVertex3f(current_pos[i, 0], current_pos[i, 1], current_pos[i, 2])
        else:
            glColor4f(0.1, 0.5, 1.0, 0.8)  
            glVertex3f(current_pos[i, 0], current_pos[i, 1], current_pos[i, 2])
    glEnd()

    if display_mode == 1:
        draw_text_on_screen("IT CLUB", abstract_text_color, WIDTH / 2, 40, font)

    pygame.display.flip()
    clock.tick(60)

cv2.destroyAllWindows()
pygame.quit()