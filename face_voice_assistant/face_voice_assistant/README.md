# Face & Voice Wake-Up Assistant

Python webcam app with face detection, optional owner recognition, eye-closure wake-up alerts, and offline text-to-speech.

## Install
Recommended: Python 3.11 or 3.12 (MediaPipe wheels may not be available on Python 3.14).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

## Keys
- `R`: Register your face (look straight at camera, good lighting).
- `V`: Change available voice.
- `M`: Mute/unmute.
- `S`: Cycle sleep alert threshold (5/10/15 seconds).
- `Q`: Quit.

Data is saved in `data/owner_face.npy` on your computer. Delete this file to reset enrollment.

## Notes
- Recognition is a simple OpenCV LBPH face recognizer, not secure biometric authentication. It needs the `opencv-contrib-python` package, installed separately if recognition is desired; the installer requirements include it.
- Eyes closed for several seconds can trigger a false alert. Not a medical sleep detector.
- Voices depend on those installed in Windows.
