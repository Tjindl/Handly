"""
Phase 1: Gesture Data Collection Script
----------------------------------------
Controls:
  1-9 / a-z  →  select a gesture class label
  SPACE       →  save current frame's landmarks to CSV
  H           →  toggle landmark overlay
  Q           →  quit and save

Usage:
  python collect_gestures.py

Output:
  gesture_data.csv  — rows of 63 landmark values + label
"""

import cv2
import mediapipe as mp
import csv
import os
import time
import numpy as np
from collections import defaultdict

# ── Config ────────────────────────────────────────────────────────────────────

OUTPUT_FILE = "gesture_data.csv"
TARGET_SAMPLES = 200          # samples to collect per class (just a guide)
LANDMARK_COLOR = (0, 255, 170)
CONNECTION_COLOR = (0, 180, 120)
FONT = cv2.FONT_HERSHEY_SIMPLEX

GESTURE_LABELS = {
    "1": "open_palm",
    "2": "fist",
    "3": "point",
    "4": "peace",
    "5": "thumbs_up",
    "6": "pinch",
    "7": "ok",
    "8": "rock",
    "9": "call_me",
}

# ── MediaPipe Setup ────────────────────────────────────────────────────────────

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6,
)

# ── CSV Setup ──────────────────────────────────────────────────────────────────

def init_csv(path):
    headers = []
    for i in range(21):
        headers += [f"lm{i}_x", f"lm{i}_y", f"lm{i}_z"]
    headers.append("label")
    file_exists = os.path.isfile(path)
    f = open(path, "a", newline="")
    writer = csv.writer(f)
    if not file_exists:
        writer.writerow(headers)
    return f, writer


def normalize_landmarks(landmarks, image_w, image_h):
    """
    Normalize landmarks relative to wrist (landmark 0) and
    scale by hand bounding box size — makes classifier position-invariant.
    """
    pts = np.array([[lm.x * image_w, lm.y * image_h, lm.z * image_w]
                    for lm in landmarks.landmark])

    # Translate so wrist is at origin
    pts -= pts[0]

    # Scale by the distance from wrist to middle finger MCP (landmark 9)
    scale = np.linalg.norm(pts[9]) + 1e-6
    pts /= scale

    return pts.flatten().tolist()


def count_existing(path):
    counts = defaultdict(int)
    if not os.path.isfile(path):
        return counts
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            counts[row["label"]] += 1
    return counts


# ── Drawing Helpers ───────────────────────────────────────────────────────────

def draw_landmarks(frame, hand_landmarks):
    mp_drawing.draw_landmarks(
        frame,
        hand_landmarks,
        mp_hands.HAND_CONNECTIONS,
        mp_drawing.DrawingSpec(color=LANDMARK_COLOR, thickness=2, circle_radius=4),
        mp_drawing.DrawingSpec(color=CONNECTION_COLOR, thickness=2),
    )


def draw_hud(frame, current_label, counts, saved_flash, show_landmarks, h, w):
    overlay = frame.copy()

    # ── Left panel background
    cv2.rectangle(overlay, (0, 0), (260, h), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # ── Title
    cv2.putText(frame, "GESTURE COLLECTOR", (10, 30), FONT, 0.55,
                (0, 255, 170), 1, cv2.LINE_AA)
    cv2.line(frame, (10, 38), (250, 38), (0, 255, 170), 1)

    # ── Gesture list
    y = 60
    for key, name in GESTURE_LABELS.items():
        count = counts.get(name, 0)
        bar_pct = min(count / TARGET_SAMPLES, 1.0)
        is_active = (name == current_label)

        color = (0, 255, 170) if is_active else (120, 120, 120)
        prefix = "▶ " if is_active else "  "

        cv2.putText(frame, f"{prefix}[{key}] {name}", (10, y), FONT, 0.42,
                    color, 1, cv2.LINE_AA)

        # Mini progress bar
        bar_x, bar_y = 10, y + 4
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + 200, bar_y + 5),
                      (40, 40, 40), -1)
        if bar_pct > 0:
            bar_color = (0, 200, 120) if bar_pct < 1.0 else (0, 255, 50)
            cv2.rectangle(frame, (bar_x, bar_y),
                          (bar_x + int(200 * bar_pct), bar_y + 5),
                          bar_color, -1)

        cv2.putText(frame, f"{count}", (218, y), FONT, 0.38,
                    (160, 160, 160), 1, cv2.LINE_AA)
        y += 36

    # ── Controls hint
    cv2.line(frame, (10, h - 80), (250, h - 80), (50, 50, 50), 1)
    hints = [
        "SPACE  save sample",
        f"H      landmarks {'ON' if show_landmarks else 'OFF'}",
        "Q      quit & save",
    ]
    for i, hint in enumerate(hints):
        cv2.putText(frame, hint, (10, h - 60 + i * 18), FONT, 0.38,
                    (100, 100, 100), 1, cv2.LINE_AA)

    # ── Active label display (top right)
    if current_label:
        label_text = f"Label: {current_label}"
        (tw, th), _ = cv2.getTextSize(label_text, FONT, 0.7, 2)
        cv2.rectangle(frame, (w - tw - 20, 8), (w - 8, 8 + th + 12),
                      (20, 20, 20), -1)
        cv2.putText(frame, label_text, (w - tw - 14, 8 + th + 4), FONT, 0.7,
                    (0, 230, 140), 2, cv2.LINE_AA)

    # ── Flash effect on save
    if saved_flash > 0:
        alpha = saved_flash / 12
        flash = frame.copy()
        cv2.rectangle(flash, (260, 0), (w, h), (0, 255, 150), -1)
        cv2.addWeighted(flash, alpha * 0.25, frame, 1 - alpha * 0.25, 0, frame)
        saved_text = "SAVED!"
        (sw, sh), _ = cv2.getTextSize(saved_text, FONT, 1.4, 3)
        cx, cy = (260 + w) // 2, h // 2
        cv2.putText(frame, saved_text, (cx - sw // 2, cy + sh // 2), FONT,
                    1.4, (0, 255, 150), 3, cv2.LINE_AA)


# ── Main Loop ─────────────────────────────────────────────────────────────────

def main():
    csv_file, writer = init_csv(OUTPUT_FILE)
    counts = count_existing(OUTPUT_FILE)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    current_label = None
    show_landmarks = True
    saved_flash = 0          # countdown frames for save flash effect
    last_saved_time = 0

    print("\n🖐  Gesture Data Collector")
    print("──────────────────────────")
    print("Press 1–9 to select a gesture label, then SPACE to save samples.")
    print(f"Output → {OUTPUT_FILE}\n")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)   # mirror so it feels natural
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        normalized = None
        if results.multi_hand_landmarks:
            hand_lms = results.multi_hand_landmarks[0]
            normalized = normalize_landmarks(hand_lms, w, h)
            if show_landmarks:
                draw_landmarks(frame, hand_lms)

        draw_hud(frame, current_label, counts, saved_flash, show_landmarks, h, w)

        # ── No hand warning
        if not results.multi_hand_landmarks:
            cv2.putText(frame, "No hand detected", (w // 2 - 100, h - 20),
                        FONT, 0.6, (60, 60, 200), 2, cv2.LINE_AA)

        cv2.imshow("Gesture Collector", frame)
        if saved_flash > 0:
            saved_flash -= 1

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("h"):
            show_landmarks = not show_landmarks

        elif chr(key) in GESTURE_LABELS:
            current_label = GESTURE_LABELS[chr(key)]
            print(f"  Label set → {current_label}")

        elif key == ord(" "):
            now = time.time()
            if normalized is None:
                print("  ⚠  No hand in frame — move closer to the camera")
            elif current_label is None:
                print("  ⚠  No label selected — press 1–9 first")
            elif now - last_saved_time < 0.05:   # 50ms debounce
                pass
            else:
                writer.writerow(normalized + [current_label])
                csv_file.flush()
                counts[current_label] += 1
                saved_flash = 12
                last_saved_time = now
                print(f"  ✓  Saved [{current_label}] — total: {counts[current_label]}")

    cap.release()
    csv_file.close()
    cv2.destroyAllWindows()

    print("\n── Collection Summary ──")
    total = 0
    for label, count in sorted(counts.items()):
        bar = "█" * min(count // 10, 20)
        print(f"  {label:<12} {count:>4} samples  {bar}")
        total += count
    print(f"\n  Total: {total} samples saved to '{OUTPUT_FILE}'")


if __name__ == "__main__":
    main()