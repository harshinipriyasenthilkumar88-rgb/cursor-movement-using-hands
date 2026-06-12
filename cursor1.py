"""
╔══════════════════════════════════════════════════════════════════╗
║         ADVANCED HAND GESTURE CURSOR CONTROLLER v3.0            ║
║         Built with MediaPipe + OpenCV + PyAutoGUI               ║
╚══════════════════════════════════════════════════════════════════╝

GESTURES:
  ☝  Index only          → Move cursor
  🤏 Pinch               → Left Click / Hold (drag)
  ✌  Index + Middle      → Right Click
  👌 OK sign             → Double Click
  🖖 3 fingers           → Scroll (move hand up/down)
  🖐  All fingers         → Screenshot
  ✊  Fist               → Freeze / Pause
  👍 Thumb only          → Toggle cursor speed
  🤙 Pinky + Thumb       → Alt+Tab (switch windows)

KEYBOARD SHORTCUTS (while window focused):
  Q  → Quit
  P  → Pause / Resume detection
  D  → Toggle debug overlay
  S  → Toggle speed mode (fast/precise)
  H  → Show/hide help

REQUIREMENTS:
  pip install opencv-python mediapipe pyautogui numpy scipy

"""

import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time
import math
import collections
import threading
import sys
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
from scipy.signal import savgol_filter

# ═══════════════════════════════════════════════════════════════
#  CONFIG
# ═══════════════════════════════════════════════════════════════
@dataclass
class Config:
    camera_id:          int   = 0
    frame_w:            int   = 1280
    frame_h:            int   = 720
    # Smoothing
    smooth_window:      int   = 7       # Savitzky-Golay window (odd number)
    smooth_poly:        int   = 2       # polynomial order
    kalman_enabled:     bool  = True
    # Thresholds
    pinch_click_thr:    float = 0.042
    pinch_drag_thr:     float = 0.055
    ok_thr:             float = 0.048
    dbl_click_ms:       int   = 350     # max ms between clicks for double-click
    hold_frames:        int   = 8       # frames pinch must hold to start drag
    # Mapping
    margin_x:           float = 0.12
    margin_y:           float = 0.12
    speed_normal:       float = 1.0
    speed_fast:         float = 1.85
    speed_precise:      float = 0.45
    # UI
    show_trail:         bool  = True
    trail_length:       int   = 22
    show_landmarks:     bool  = True
    show_debug:         bool  = False
    show_help:          bool  = True

CFG = Config()
pyautogui.FAILSAFE = True
pyautogui.PAUSE    = 0

# ═══════════════════════════════════════════════════════════════
#  KALMAN FILTER  (1D, applied per axis)
# ═══════════════════════════════════════════════════════════════
class Kalman1D:
    def __init__(self, R=8.0, Q=0.1):
        self.R = R      # measurement noise
        self.Q = Q      # process noise
        self.P = 1.0
        self.x = 0.0
        self.K = 0.0
        self.initialized = False

    def update(self, z):
        if not self.initialized:
            self.x = z
            self.initialized = True
            return z
        self.P += self.Q
        self.K  = self.P / (self.P + self.R)
        self.x  = self.x + self.K * (z - self.x)
        self.P  = (1 - self.K) * self.P
        return self.x

# ═══════════════════════════════════════════════════════════════
#  CURSOR SMOOTHER  (Kalman + Savitzky-Golay)
# ═══════════════════════════════════════════════════════════════
class CursorSmoother:
    def __init__(self):
        self.kx = Kalman1D(R=6.0, Q=0.15)
        self.ky = Kalman1D(R=6.0, Q=0.15)
        self.buf_x = collections.deque(maxlen=CFG.smooth_window)
        self.buf_y = collections.deque(maxlen=CFG.smooth_window)

    def smooth(self, x, y):
        kx = self.kx.update(x)
        ky = self.ky.update(y)
        self.buf_x.append(kx)
        self.buf_y.append(ky)
        if len(self.buf_x) >= CFG.smooth_window:
            arr_x = np.array(self.buf_x)
            arr_y = np.array(self.buf_y)
            sx = savgol_filter(arr_x, CFG.smooth_window, CFG.smooth_poly)[-1]
            sy = savgol_filter(arr_y, CFG.smooth_window, CFG.smooth_poly)[-1]
            return sx, sy
        return kx, ky

# ═══════════════════════════════════════════════════════════════
#  GESTURE HISTORY  (temporal smoothing of gesture labels)
# ═══════════════════════════════════════════════════════════════
class GestureHistory:
    def __init__(self, size=6):
        self.buf = collections.deque(maxlen=size)

    def add(self, g):
        self.buf.append(g)

    def dominant(self):
        if not self.buf:
            return "none"
        counts = collections.Counter(self.buf)
        return counts.most_common(1)[0][0]

# ═══════════════════════════════════════════════════════════════
#  HAND ANALYZER
# ═══════════════════════════════════════════════════════════════
FINGER_TIPS  = [4, 8, 12, 16, 20]
FINGER_DIPS  = [3, 7, 11, 15, 19]
FINGER_PIPS  = [2, 6, 10, 14, 18]
FINGER_MCPS  = [1, 5, 9, 13, 17]

def lm_point(lm, idx):
    return np.array([lm[idx].x, lm[idx].y, lm[idx].z])

def dist3d(a, b):
    return np.linalg.norm(a - b)

def fingers_up(lm, handedness="Right"):
    up = []
    # Thumb — compare x based on hand side
    flip = 1 if handedness == "Right" else -1
    up.append(flip * (lm[4].x - lm[3].x) < -0.01)
    # 4 fingers — tip y vs pip y
    for tip, pip in zip(FINGER_TIPS[1:], FINGER_PIPS[1:]):
        up.append(lm[tip].y < lm[pip].y - 0.01)
    return up  # [thumb, index, middle, ring, pinky]

def hand_openness(lm):
    """0=fist, 1=open — based on average fingertip-to-wrist distance."""
    wrist = lm_point(lm, 0)
    dists = [dist3d(lm_point(lm, t), wrist) for t in FINGER_TIPS]
    palm_size = dist3d(lm_point(lm, 0), lm_point(lm, 9))
    return np.mean(dists) / (palm_size + 1e-6)

def classify_gesture(lm, handedness="Right"):
    up   = fingers_up(lm, handedness)
    n_up = sum(up)

    # Distances
    idx_tip   = lm_point(lm, 8)
    mid_tip   = lm_point(lm, 12)
    thu_tip   = lm_point(lm, 4)
    pin_tip   = lm_point(lm, 20)
    wrist     = lm_point(lm, 0)

    pinch_d = dist3d(idx_tip, thu_tip)
    ok_d    = dist3d(mid_tip, thu_tip)
    palm_d  = dist3d(wrist, lm_point(lm, 9))
    pinch_n = pinch_d / (palm_d + 1e-6)
    ok_n    = ok_d    / (palm_d + 1e-6)

    # ── Fist ────────────────────────────────────────────
    if n_up == 0:
        return "fist"

    # ── Thumb only ──────────────────────────────────────
    if up[0] and not any(up[1:]):
        return "thumb"

    # ── Pinky + Thumb (call me / alt-tab) ───────────────
    if up[0] and up[4] and not up[1] and not up[2] and not up[3]:
        return "call_me"

    # ── Pinch (index + thumb close, others curled) ──────
    if pinch_n < CFG.pinch_click_thr:
        return "pinch"

    # ── OK (middle + thumb close) ───────────────────────
    if ok_n < CFG.ok_thr and up[1] and not up[3] and not up[4]:
        return "ok"

    # ── Index only → move ────────────────────────────────
    if up[1] and not up[2] and not up[3] and not up[4]:
        return "index"

    # ── Two fingers (index + middle) ────────────────────
    if up[1] and up[2] and not up[3] and not up[4]:
        return "two_fingers"

    # ── Three fingers ────────────────────────────────────
    if up[1] and up[2] and up[3] and not up[4]:
        return "three_fingers"

    # ── Four fingers ─────────────────────────────────────
    if up[1] and up[2] and up[3] and up[4] and not up[0]:
        return "four_fingers"

    # ── Open hand ────────────────────────────────────────
    if n_up == 5:
        return "open_hand"

    return "other"

# ═══════════════════════════════════════════════════════════════
#  SCREEN MAPPER
# ═══════════════════════════════════════════════════════════════
SCR_W, SCR_H = pyautogui.size()

def map_to_screen(nx, ny, speed=1.0):
    ax = (nx - CFG.margin_x) / (1 - 2 * CFG.margin_x)
    ay = (ny - CFG.margin_y) / (1 - 2 * CFG.margin_y)
    ax = float(np.clip(ax, 0, 1))
    ay = float(np.clip(ay, 0, 1))
    if speed != 1.0:
        cx, cy = pyautogui.position()
        tx = int(ax * SCR_W)
        ty = int(ay * SCR_H)
        tx = cx + int((tx - cx) * speed)
        ty = cy + int((ty - cy) * speed)
        tx = int(np.clip(tx, 0, SCR_W - 1))
        ty = int(np.clip(ty, 0, SCR_H - 1))
        return tx, ty
    return int(ax * SCR_W), int(ay * SCR_H)

# ═══════════════════════════════════════════════════════════════
#  VISUAL HELPERS
# ═══════════════════════════════════════════════════════════════
GESTURE_COLORS = {
    "index":         (0,   220, 255),
    "pinch":         (0,   80,  255),
    "ok":            (50,  255, 100),
    "two_fingers":   (255, 200, 0  ),
    "three_fingers": (180, 0,   255),
    "four_fingers":  (255, 100, 0  ),
    "open_hand":     (0,   255, 200),
    "fist":          (80,  80,  80 ),
    "thumb":         (255, 165, 0  ),
    "call_me":       (255, 60,  180),
    "other":         (140, 140, 140),
    "none":          (60,  60,  60 ),
}

GESTURE_LABELS = {
    "index":         "☝  Move cursor",
    "pinch":         "🤏  Click / Drag",
    "ok":            "👌  Double Click",
    "two_fingers":   "✌  Right Click",
    "three_fingers": "🖖  Scroll",
    "four_fingers":  "🖐  Screenshot",
    "open_hand":     "🖐  Screenshot",
    "fist":          "✊  Freeze",
    "thumb":         "👍  Speed toggle",
    "call_me":       "🤙  Alt+Tab",
    "other":         "   —",
    "none":          "   No hand",
}

HELP_LINES = [
    "GESTURES",
    "☝  Index only   = Move",
    "🤏 Pinch         = Click / Drag",
    "👌 OK sign       = Double click",
    "✌  2 fingers    = Right click",
    "🖖 3 fingers     = Scroll",
    "🖐  Open hand    = Screenshot",
    "✊  Fist         = Freeze",
    "👍 Thumb only    = Speed toggle",
    "🤙 Pinky+Thumb   = Alt+Tab",
    "",
    "KEYS  Q=quit  P=pause",
    "      D=debug  S=speed",
]

def alpha_rect(img, x, y, rw, rh, color, alpha=0.55):
    ih, iw = img.shape[:2]
    x1, y1 = max(0, int(x)),        max(0, int(y))
    x2, y2 = min(iw, int(x + rw)),  min(ih, int(y + rh))
    if x2 <= x1 or y2 <= y1:
        return
    sub   = img[y1:y2, x1:x2]
    rect  = np.full_like(sub, color)
    blend = cv2.addWeighted(sub, 1 - alpha, rect, alpha, 0)
    if blend is not None and blend.shape == sub.shape:
        img[y1:y2, x1:x2] = blend

def put_text(img, text, x, y, scale=0.6, color=(255,255,255), thickness=1, shadow=True):
    if shadow:
        cv2.putText(img, text, (x+1, y+1), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (0,0,0), thickness+1, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)

def draw_rounded_rect(img, x1, y1, x2, y2, r, color, thickness=2):
    cv2.line(img,  (x1+r, y1), (x2-r, y1), color, thickness)
    cv2.line(img,  (x1+r, y2), (x2-r, y2), color, thickness)
    cv2.line(img,  (x1, y1+r), (x1, y2-r), color, thickness)
    cv2.line(img,  (x2, y1+r), (x2, y2-r), color, thickness)
    cv2.ellipse(img, (x1+r, y1+r), (r,r), 180, 0, 90, color, thickness)
    cv2.ellipse(img, (x2-r, y1+r), (r,r), 270, 0, 90, color, thickness)
    cv2.ellipse(img, (x1+r, y2-r), (r,r),  90, 0, 90, color, thickness)
    cv2.ellipse(img, (x2-r, y2-r), (r,r),   0, 0, 90, color, thickness)

def draw_finger_dots(frame, lm_list, h, w, color):
    for idx in FINGER_TIPS:
        cx = int(lm_list[idx].x * w)
        cy = int(lm_list[idx].y * h)
        cv2.circle(frame, (cx, cy), 8,  color, -1)
        cv2.circle(frame, (cx, cy), 10, (255,255,255), 1)

# ═══════════════════════════════════════════════════════════════
#  NOTIFICATION SYSTEM
# ═══════════════════════════════════════════════════════════════
@dataclass
class Notification:
    text:  str
    color: Tuple[int,int,int]
    born:  float = field(default_factory=time.time)
    ttl:   float = 1.4

notifs: List[Notification] = []
notif_lock = threading.Lock()

def notify(text, color=(255,255,255)):
    with notif_lock:
        notifs.append(Notification(text, color))

def draw_notifications(frame, h, w):
    now = time.time()
    with notif_lock:
        alive = [n for n in notifs if now - n.born < n.ttl]
        notifs.clear()
        notifs.extend(alive)
    for i, n in enumerate(reversed(alive[-4:])):
        age   = now - n.born
        alpha = max(0, 1 - age / n.ttl)
        col   = tuple(int(c * alpha) for c in n.color)
        put_text(frame, n.text, w//2 - 120, h - 60 - i*28,
                 scale=0.75, color=col, thickness=2)

# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════
def main():
    cap = cv2.VideoCapture(CFG.camera_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CFG.frame_w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CFG.frame_h)
    cap.set(cv2.CAP_PROP_FPS, 60)

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    mp_hands  = mp.solutions.hands
    mp_draw   = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    smoother      = CursorSmoother()
    gest_history  = GestureHistory(size=5)

    # State
    paused         = False
    debug          = CFG.show_debug
    show_help      = CFG.show_help
    speed_mode     = "normal"   # normal / fast / precise
    prev_gesture   = "none"
    pinch_frames   = 0
    is_dragging    = False
    freeze         = False
    last_click_t   = 0.0
    scroll_prev_y  = None
    trail          = collections.deque(maxlen=CFG.trail_length)
    fps_buf        = collections.deque(maxlen=30)
    prev_t         = time.time()
    screenshot_cooldown = 0
    alttab_cooldown     = 0

    SPEED_MAP = {
        "normal":  CFG.speed_normal,
        "fast":    CFG.speed_fast,
        "precise": CFG.speed_precise,
    }

    with mp_hands.Hands(
        model_complexity=1,
        max_num_hands=1,
        min_detection_confidence=0.80,
        min_tracking_confidence=0.75,
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Cannot read camera. Check CAMERA_ID in Config.")
                break

            frame = cv2.flip(frame, 1)
            now   = time.time()
            fps_buf.append(1.0 / max(now - prev_t, 1e-9))
            prev_t = now
            fps = np.mean(fps_buf)

            overlay = frame.copy()

            # ── Active zone rectangle ──────────────────────
            ax1 = int(CFG.margin_x * w);  ax2 = int((1-CFG.margin_x) * w)
            ay1 = int(CFG.margin_y * h);  ay2 = int((1-CFG.margin_y) * h)
            zone_color = (0, 255, 140) if not freeze else (60, 60, 200)
            draw_rounded_rect(overlay, ax1, ay1, ax2, ay2, 14, zone_color, 2)

            gesture = "none"

            if not paused:
                rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb)

                if results.multi_hand_landmarks and results.multi_handedness:
                    hand_lm   = results.multi_hand_landmarks[0]
                    hand_side = results.multi_handedness[0].classification[0].label
                    lm        = hand_lm.landmark

                    # Draw skeleton
                    if CFG.show_landmarks:
                        mp_draw.draw_landmarks(
                            overlay, hand_lm,
                            mp_hands.HAND_CONNECTIONS,
                            mp_styles.get_default_hand_landmarks_style(),
                            mp_styles.get_default_hand_connections_style(),
                        )

                    raw_g = classify_gesture(lm, hand_side)
                    gest_history.add(raw_g)
                    gesture = gest_history.dominant()

                    # Index tip → cursor position
                    ix, iy = lm[8].x, lm[8].y
                    speed  = SPEED_MAP[speed_mode]
                    tx, ty = map_to_screen(ix, iy, speed)
                    sx, sy = smoother.smooth(tx, ty)
                    sx, sy = int(sx), int(sy)

                    if CFG.show_trail:
                        px = int(ix * w)
                        py = int(iy * h)
                        trail.append((px, py, gesture))

                    draw_finger_dots(overlay, lm, h, w, GESTURE_COLORS.get(gesture, (180,180,180)))

                    # ── ACT ON GESTURE ─────────────────────
                    if gesture == "fist":
                        freeze = True

                    elif gesture == "index":
                        freeze = False
                        scroll_prev_y = None
                        if is_dragging:
                            pyautogui.mouseUp()
                            is_dragging = False
                        pyautogui.moveTo(sx, sy, _pause=False)

                    elif gesture == "pinch":
                        freeze = False
                        scroll_prev_y = None
                        pyautogui.moveTo(sx, sy, _pause=False)
                        pinch_frames += 1
                        if pinch_frames == 1 and not is_dragging:
                            # First pinch frame — check double click
                            dt = now - last_click_t
                            if dt < CFG.dbl_click_ms / 1000:
                                pyautogui.doubleClick()
                                notify("Double Click!", (50, 255, 100))
                            else:
                                pyautogui.click()
                                notify("Click!", (0, 180, 255))
                            last_click_t = now
                        elif pinch_frames >= CFG.hold_frames and not is_dragging:
                            pyautogui.mouseDown()
                            is_dragging = True
                            notify("Drag started…", (255, 160, 0))
                        elif is_dragging:
                            pass  # cursor already moved above

                    else:
                        pinch_frames = 0
                        if is_dragging:
                            pyautogui.mouseUp()
                            is_dragging = False
                            notify("Drag released", (255, 200, 80))

                    if gesture == "ok" and prev_gesture != "ok":
                        pyautogui.doubleClick()
                        notify("Double Click!", (50, 255, 100))

                    if gesture == "two_fingers":
                        freeze = False
                        scroll_prev_y = None
                        pyautogui.moveTo(sx, sy, _pause=False)
                        if prev_gesture != "two_fingers":
                            pyautogui.rightClick()
                            notify("Right Click!", (255, 200, 0))

                    if gesture == "three_fingers":
                        freeze = False
                        mid_y = lm[12].y
                        pyautogui.moveTo(sx, sy, _pause=False)
                        if scroll_prev_y is not None:
                            dy = (scroll_prev_y - mid_y) * 1200
                            if abs(dy) > 1.5:
                                pyautogui.scroll(int(dy))
                        scroll_prev_y = mid_y

                    if gesture in ("open_hand", "four_fingers"):
                        freeze = False
                        if screenshot_cooldown <= 0:
                            pyautogui.screenshot("screenshot.png")
                            notify("Screenshot saved!", (0, 255, 200))
                            screenshot_cooldown = 40

                    if gesture == "thumb" and prev_gesture != "thumb":
                        modes = ["normal", "fast", "precise"]
                        speed_mode = modes[(modes.index(speed_mode) + 1) % len(modes)]
                        notify(f"Speed: {speed_mode.upper()}", (255, 165, 0))

                    if gesture == "call_me" and prev_gesture != "call_me":
                        if alttab_cooldown <= 0:
                            pyautogui.hotkey("alt", "tab")
                            notify("Alt+Tab!", (255, 60, 180))
                            alttab_cooldown = 30

                    if screenshot_cooldown > 0: screenshot_cooldown -= 1
                    if alttab_cooldown    > 0: alttab_cooldown    -= 1

                    prev_gesture = gesture

                else:
                    gest_history.add("none")
                    gesture = "none"
                    pinch_frames = 0
                    if is_dragging:
                        pyautogui.mouseUp()
                        is_dragging = False
                    scroll_prev_y = None
                    trail.clear()

            # ── TRAIL ─────────────────────────────────────
            if CFG.show_trail and len(trail) > 1:
                pts = list(trail)
                for i in range(1, len(pts)):
                    alpha_f = i / len(pts)
                    col = GESTURE_COLORS.get(pts[i][2], (180,180,180))
                    col_a = tuple(int(c * alpha_f) for c in col)
                    cv2.line(overlay, pts[i-1][:2], pts[i][:2], col_a, 2)

            # ── BLEND overlay ─────────────────────────────
            frame = cv2.addWeighted(overlay, 0.85, frame, 0.15, 0)

            # ── GESTURE PANEL (top left) ───────────────────
            g_col = GESTURE_COLORS.get(gest_history.dominant(), (140,140,140))
            alpha_rect(frame, 8, 8, 240, 70, (20,20,20), 0.65)
            draw_rounded_rect(frame, 8, 8, 248, 78, 8, g_col, 2)
            label = GESTURE_LABELS.get(gest_history.dominant(), "—")
            put_text(frame, label, 18, 34, scale=0.65, color=g_col, thickness=2)
            put_text(frame, f"Speed: {speed_mode.upper()}  FPS: {fps:.0f}",
                     18, 60, scale=0.50, color=(180,180,180))

            # ── STATUS BADGES (top right) ──────────────────
            badges = []
            if paused:       badges.append(("PAUSED",    (0,  80, 255)))
            if freeze:       badges.append(("FROZEN",    (80, 80, 80 )))
            if is_dragging:  badges.append(("DRAGGING",  (255,120, 0 )))
            for bi, (btxt, bcol) in enumerate(badges):
                fw = frame.shape[1]
                bx = fw - 144
                by = 32 + bi * 38
                alpha_rect(frame, bx, by - 22, 140, 28, bcol, 0.55)
                put_text(frame, btxt, bx + 6, by, scale=0.65, color=(255,255,255), thickness=2)

            # ── ACTIVE ZONE LABEL ─────────────────────────
            put_text(frame, "ACTIVE ZONE", ax1+8, ay1+20,
                     scale=0.45, color=zone_color)

            # ── HELP PANEL ────────────────────────────────
            if show_help:
                ph, pw = len(HELP_LINES)*20+20, 240
                alpha_rect(frame, w-pw-12, h-ph-12, pw+4, ph+4, (10,10,10), 0.70)
                for i, line in enumerate(HELP_LINES):
                    col = (255,220,60) if i==0 else (200,200,200)
                    put_text(frame, line, w-pw-4, h-ph+i*20,
                             scale=0.42, color=col)

            # ── DEBUG OVERLAY ─────────────────────────────
            if debug:
                try:
                    put_text(frame, f"Gesture raw: {gesture}",
                             8, h-80, scale=0.5, color=(200,255,200))
                    put_text(frame, f"Smoothed: {gest_history.dominant()}",
                             8, h-58, scale=0.5, color=(200,255,200))
                    put_text(frame, f"Pinch frames: {pinch_frames}",
                             8, h-36, scale=0.5, color=(200,255,200))
                except Exception:
                    pass

            # ── PAUSED OVERLAY ────────────────────────────
            if paused:
                alpha_rect(frame, w//2-80, h//2-24, 160, 50, (0,0,0), 0.60)
                put_text(frame, "DETECTION PAUSED", w//2-76, h//2+4,
                         scale=0.70, color=(0,120,255), thickness=2)

            draw_notifications(frame, h, w)

            # ── KEY BINDINGS ──────────────────────────────
            put_text(frame, "Q=quit  P=pause  D=debug  S=speed  H=help",
                     ax1, ay2+22, scale=0.44, color=(160,160,160))

            cv2.imshow("Advanced Hand Cursor Control", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            elif key == ord('p'):
                paused = not paused
                notify(f"{'Paused' if paused else 'Resumed'}", (0,140,255))
            elif key == ord('d'):
                debug = not debug
                notify(f"Debug {'ON' if debug else 'OFF'}", (200,200,100))
            elif key == ord('s'):
                modes = ["normal","fast","precise"]
                speed_mode = modes[(modes.index(speed_mode)+1) % len(modes)]
                notify(f"Speed: {speed_mode.upper()}", (255,165,0))
            elif key == ord('h'):
                show_help = not show_help

    cap.release()
    cv2.destroyAllWindows()
    if is_dragging:
        pyautogui.mouseUp()
    print("Hand cursor control stopped.")

if __name__ == "__main__":
    try:
        from scipy.signal import savgol_filter
    except ImportError:
        print("[WARNING] scipy not found — falling back to simple smoothing")
        def savgol_filter(arr, *a, **kw):
            return arr
    main()