"""
Phase 3: Gesture Action Layer
------------------------------
Maps hand gestures to system controls using the trained Random Forest model.

Gesture → Action mapping:
  thumbs_up   →  Volume Up
  fist        →  Volume Down
  open_palm   →  Play / Pause
  point       →  Next Track
  rock        →  Previous Track
  ok          →  Mute Toggle

Controls:
  Q           →  Quit
  H           →  Toggle landmark overlay

Requirements:
  pip install pyautogui pynput
"""

import cv2
import mediapipe as mp
import numpy as np
import pickle
import time
from collections import deque

# ── Platform-specific system controls (macOS) ─────────────────────────────────
import subprocess

def volume_up():
    subprocess.run(["osascript", "-e",
        "set volume output volume (output volume of (get volume settings) + 10)"])

def volume_down():
    subprocess.run(["osascript", "-e",
        "set volume output volume (output volume of (get volume settings) - 10)"])

def mute_toggle():
    subprocess.run(["osascript", "-e",
        "set volume output muted (not (output muted of (get volume settings)))"])

def play_pause():
    subprocess.run(["osascript", "-e",
        'tell application "Music" to playpause'])

def next_track():
    subprocess.run(["osascript", "-e",
        'tell application "Music" to next track'])

def prev_track():
    subprocess.run(["osascript", "-e",
        'tell application "Music" to previous track'])

# ── Gesture → Action map ──────────────────────────────────────────────────────

GESTURE_ACTIONS = {
    "thumbs_up":  ("Volume Up 🔊",    volume_up),
    "fist":       ("Volume Down 🔉",  volume_down),
    "open_palm":  ("Play / Pause ⏯",  play_pause),
    "point":      ("Next Track ⏭",    next_track),
    "rock":       ("Prev Track ⏮",    prev_track),
    "ok":         ("Mute Toggle 🔇",  mute_toggle),
}

ACTIVE_GESTURES = set(GESTURE_ACTIONS.keys())

# ── Config ────────────────────────────────────────────────────────────────────

MODEL_PATH      = "gesture_rf.pkl"
DEBOUNCE_FRAMES = 8      # gesture must hold for N frames before firing
COOLDOWN_SEC    = 1.2    # minimum seconds between consecutive actions
FONT            = cv2.FONT_HERSHEY_SIMPLEX

# ── Load model ────────────────────────────────────────────────────────────────

with open(MODEL_PATH, "rb") as f:
    bundle = pickle.load(f)

model = bundle["model"]
le    = bundle["label_encoder"]
print(f"Model loaded ✓  ({len(le.classes_)} classes)")

# ── MediaPipe ─────────────────────────────────────────────────────────────────

mp_hands    = mp.solutions.hands
mp_drawing  = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.75,
    min_tracking_confidence=0.65,
)

# ── Landmark normalization (must match Phase 1) ───────────────────────────────

def normalize_landmarks(landmarks, w, h):
    pts = np.array([[lm.x * w, lm.y * h, lm.z * w]
                    for lm in landmarks.landmark])
    pts -= pts[0]
    scale = np.linalg.norm(pts[9]) + 1e-6
    pts /= scale
    return pts.flatten().reshape(1, -1)

# ── HUD drawing ───────────────────────────────────────────────────────────────

def draw_hud(frame, gesture, confidence, action_label, flash, last_actions, h, w):
    # Left panel
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (270, h), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    cv2.putText(frame, "HANDLY", (14, 32), FONT, 0.8, (0, 255, 170), 2, cv2.LINE_AA)
    cv2.putText(frame, "gesture controller", (14, 52), FONT, 0.38, (80, 180, 120), 1, cv2.LINE_AA)
    cv2.line(frame, (14, 62), (256, 62), (0, 255, 170), 1)

    # Gesture list
    y = 85
    for g, (label, _) in GESTURE_ACTIONS.items():
        is_active = (g == gesture)
        color = (0, 255, 170) if is_active else (80, 80, 80)
        prefix = "▶ " if is_active else "  "
        cv2.putText(frame, f"{prefix}{g}", (14, y), FONT, 0.42, color, 1, cv2.LINE_AA)
        cv2.putText(frame, label, (14, y + 14), FONT, 0.34,
                    (0, 180, 100) if is_active else (50, 50, 50), 1, cv2.LINE_AA)
        y += 38

    # Recent actions log
    cv2.line(frame, (14, h - 110), (256, h - 110), (40, 40, 40), 1)
    cv2.putText(frame, "Recent", (14, h - 94), FONT, 0.38, (80, 80, 80), 1, cv2.LINE_AA)
    for i, entry in enumerate(reversed(list(last_actions))):
        alpha = 1.0 - i * 0.28
        col = tuple(int(c * alpha) for c in (0, 200, 120))
        cv2.putText(frame, entry, (14, h - 74 + i * 18), FONT, 0.36, col, 1, cv2.LINE_AA)

    # Confidence bar (top right)
    if gesture and gesture in ACTIVE_GESTURES:
        bar_w = int((w - 290) * confidence)
        cv2.rectangle(frame, (280, 12), (w - 12, 32), (30, 30, 30), -1)
        bar_color = (0, 255, 170) if confidence > 0.85 else (0, 180, 255)
        cv2.rectangle(frame, (280, 12), (280 + bar_w, 32), bar_color, -1)
        cv2.putText(frame, f"{gesture}  {confidence:.0%}", (286, 27),
                    FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # Flash overlay on action fire
    if flash > 0:
        alpha = (flash / 15) * 0.35
        flash_overlay = frame.copy()
        cv2.rectangle(flash_overlay, (272, 0), (w, h), (0, 255, 150), -1)
        cv2.addWeighted(flash_overlay, alpha, frame, 1 - alpha, 0, frame)
        if action_label:
            (tw, th), _ = cv2.getTextSize(action_label, FONT, 1.1, 2)
            cx = (272 + w) // 2
            cy = h // 2
            cv2.putText(frame, action_label, (cx - tw // 2, cy + th // 2),
                        FONT, 1.1, (0, 255, 150), 2, cv2.LINE_AA)

# ── Main loop ─────────────────────────────────────────────────────────────────

def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    gesture_buffer  = deque(maxlen=DEBOUNCE_FRAMES)
    last_action_time = 0
    last_fired      = None
    flash_counter   = 0
    action_label    = ""
    last_actions    = deque(maxlen=3)
    show_landmarks  = True

    print("\n🖐  Handly — Gesture Controller")
    print("────────────────────────────────")
    print("Show your hand to the camera. Hold a gesture steady to trigger.")
    print("Q to quit.\n")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        gesture    = None
        confidence = 0.0

        if results.multi_hand_landmarks:
            hand_lms = results.multi_hand_landmarks[0]

            if show_landmarks:
                mp_drawing.draw_landmarks(
                    frame, hand_lms, mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0, 255, 170), thickness=2, circle_radius=4),
                    mp_drawing.DrawingSpec(color=(0, 180, 120), thickness=2),
                )

            features   = normalize_landmarks(hand_lms, w, h)
            pred_idx   = model.predict(features)[0]
            proba      = model.predict_proba(features)[0]
            gesture    = le.inverse_transform([pred_idx])[0]
            confidence = proba[pred_idx]

            # Only buffer gestures we have actions for
            if gesture in ACTIVE_GESTURES:
                gesture_buffer.append(gesture)
            else:
                gesture_buffer.clear()

            # Fire action if buffer is full and all agree
            if (len(gesture_buffer) == DEBOUNCE_FRAMES and
                    len(set(gesture_buffer)) == 1):

                now = time.time()
                stable_gesture = gesture_buffer[0]

                # Cooldown: don't re-fire same gesture repeatedly
                if (now - last_action_time > COOLDOWN_SEC or
                        stable_gesture != last_fired):

                    action_label, action_fn = GESTURE_ACTIONS[stable_gesture]
                    action_fn()

                    ts = time.strftime("%H:%M:%S")
                    last_actions.append(f"{ts}  {action_label}")
                    print(f"  ▶ {action_label}")

                    last_action_time = now
                    last_fired       = stable_gesture
                    flash_counter    = 15
                    gesture_buffer.clear()
        else:
            gesture_buffer.clear()
            gesture = None

        if flash_counter > 0:
            flash_counter -= 1

        draw_hud(frame, gesture, confidence, action_label,
                 flash_counter, last_actions, h, w)

        # No hand warning
        if not results.multi_hand_landmarks:
            cv2.putText(frame, "No hand detected", (w // 2 - 110, h - 20),
                        FONT, 0.6, (60, 60, 180), 2, cv2.LINE_AA)

        cv2.imshow("Handly", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("h"):
            show_landmarks = not show_landmarks

    cap.release()
    cv2.destroyAllWindows()
    print("\nHandly closed.")


if __name__ == "__main__":
    main()
