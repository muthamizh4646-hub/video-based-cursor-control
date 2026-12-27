# Video-Based Cursor Control

A real-time **Video-Based Cursor Control** system built with Python, OpenCV, NumPy, Flask, and native Windows `user32` mouse control.

## Features
- **Dual Tracking Modes**:
  - **Hand Pointer Mode (`hand`)**: YCrCb skin segmentation + contour hull analysis tracks the fingertip to move the cursor and detects closed-fist gestures for left-click.
  - **Head & Blink Mode (`head`)**: Hands-free accessibility mode using Haar frontal face tracking for cursor movement and eye-blink detection for left-click.
- **Cursor Smoothing & Dwell-Click**: Exponential moving average smoothing, jitter deadzone, sensitivity gain, and configurable dwell-click timer.
- **Safe Preview & Live OS Control**: Preview cursor movement on the **Virtual Desktop** in the web UI before enabling live Windows OS mouse control (`OS Mouse: ON`).
- **Built-in Simulator**: Test both `hand` and `head` modes (`auto_demo`, `move`, `click`, `idle`) without a physical webcam.

## Quick Start
Install dependencies:
```powershell
pip install -r requirements.txt
```

Start the web dashboard & virtual desktop preview:
```powershell
python main.py web --source sim:auto_demo --mode hand
```
Open `http://127.0.0.1:5001` in your browser.

For live webcam with OpenCV window and OS mouse control:
```powershell
python main.py cv --source webcam --mode hand --os-control
```

Run throughput benchmark:
```powershell
python main.py benchmark --source sim:auto_demo --mode hand --frames 60
```

Run tests:
```powershell
python -m unittest discover -s tests -v
```
