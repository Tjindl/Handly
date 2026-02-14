# Handly

Control your Mac with hand gestures. Handly uses a webcam and a trained Random Forest classifier to recognize hand gestures in real time and map them to media and volume controls.

![Confusion Matrix](output.png)

## Gesture Controls

| Gesture | Action |
|---------|--------|
| Thumbs Up | Volume Up |
| Fist | Volume Down |
| Open Palm | Play / Pause |
| Point | Next Track |
| Rock | Previous Track |
| OK | Mute Toggle |

## How It Works

The project has three phases:

1. **Data Collection** (`datacollection.py`) — Captures hand landmarks via MediaPipe and saves normalized 63-feature vectors (21 landmarks x 3 coords) to CSV. Includes a live HUD with per-class progress bars.

2. **Model Training** (`training.ipynb`) — Trains both a Random Forest and an MLP on the collected data. The Random Forest achieves **99.3% test accuracy** across 9 gesture classes and is used at runtime.

3. **Gesture Controller** (`handly.py`) — Runs the camera feed, classifies gestures in real time, and triggers macOS system actions (volume, playback) via AppleScript. Uses debouncing (8 frames) and cooldown (1.2s) to avoid accidental triggers.

## Setup

```bash
# Clone
git clone https://github.com/Tjindl/Handly.git
cd Handly

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install opencv-python mediapipe numpy scikit-learn
```

## Usage

### Collect gesture data (optional — pretrained model included)

```bash
python datacollection.py
```

Press `1`–`9` to select a gesture label, then `SPACE` to save samples. Press `Q` to quit.

### Run the gesture controller

```bash
python handly.py
```

Show your hand to the camera and hold a gesture steady to trigger the mapped action. Press `H` to toggle the landmark overlay, `Q` to quit.

## Requirements

- Python 3.9+
- macOS (uses AppleScript for system controls)
- Webcam

## Tech Stack

- **MediaPipe** — Hand landmark detection
- **scikit-learn** — Random Forest classifier
- **OpenCV** — Camera feed and HUD rendering
- **PyTorch** — MLP model (trained alongside RF in the notebook)
