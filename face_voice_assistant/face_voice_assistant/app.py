"""Local face detection, basic face recognition, and spoken wake-up assistant."""
import os
import queue
import random
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pyttsx3

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
MODEL = DATA / "face_model.yml"
CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
EYES = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml")
PHRASES = ["Hello! Nice to see you!", "Welcome back!", "Looking good today!", "Hope you're having a great day!"]
WAKE = ["Hey, wake up!", "Good morning! Open your eyes!", "Please wake up and take a short break!"]

class Speaker:
    def __init__(self):
        self.q = queue.Queue(maxsize=3)
        self.muted = False
        self.voice_index = 0
        self.lock = threading.Lock()
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def _run(self):
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", 165)
            voices = engine.getProperty("voices") or []
            while True:
                msg = self.q.get()
                if msg is None:
                    break
                if not self.muted:
                    with self.lock:
                        if voices:
                            engine.setProperty("voice", voices[self.voice_index % len(voices)].id)
                        engine.say(msg)
                        engine.runAndWait()
                self.q.task_done()
        except Exception as exc:
            print("Speech engine error:", exc)

    def say(self, message):
        if not self.muted and not self.q.full():
            self.q.put_nowait(message)

    def change_voice(self):
        self.voice_index += 1
        self.say("This is my new voice.")


def create_recognizer():
    if not hasattr(cv2, "face"):
        return None
    return cv2.face.LBPHFaceRecognizer_create()


def main():
    if CASCADE.empty() or EYES.empty():
        raise RuntimeError("OpenCV cascade files not found")
    speaker = Speaker()
    recognizer = create_recognizer()
    if recognizer is None:
        print("Recognition unavailable: install opencv-contrib-python")
    elif MODEL.exists():
        recognizer.read(str(MODEL))
    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    if not cam.isOpened():
        raise RuntimeError("Cannot open camera. Check permissions or camera index.")
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    samples = []
    enrolling = False
    last_greeting = 0.0
    last_alarm = 0.0
    closed_since = None
    sleep_thresholds = [5, 10, 15]
    threshold_idx = 1
    speaker.say("Face assistant is ready.")
    try:
        while True:
            ok, frame = cam.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = CASCADE.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=6, minSize=(90, 90))
            status = "No face detected"
            now = time.monotonic()
            for x, y, w, h in sorted(faces, key=lambda f: f[2]*f[3], reverse=True)[:1]:
                roi = gray[y:y+h, x:x+w]
                normalized = cv2.resize(roi, (160, 160))
                label = "Face detected"
                if enrolling:
                    if len(samples) < 40 and (len(samples) == 0 or int(now * 8) != getattr(main, "last_sample_tick", -1)):
                        samples.append(normalized.copy())
                        main.last_sample_tick = int(now * 8)
                    label = f"Registering {len(samples)}/40"
                    if len(samples) >= 40:
                        if recognizer is not None:
                            recognizer.train(samples, np.zeros(len(samples), dtype=np.int32))
                            recognizer.write(str(MODEL))
                            speaker.say("Face registration complete!")
                        enrolling = False
                        samples.clear()
                elif recognizer is not None and MODEL.exists():
                    predicted, distance = recognizer.predict(normalized)
                    label = "Welcome, Owner" if predicted == 0 and distance < 65 else "Unknown face"
                eye_boxes = EYES.detectMultiScale(roi[:int(h*.65), :], scaleFactor=1.1, minNeighbors=6, minSize=(18, 18))
                # Haar eye detection is approximate; poor lighting and glasses may cause false alarms.
                if len(eye_boxes) >= 1:
                    closed_since = None
                    status = label + " | Eyes detected"
                else:
                    if closed_since is None:
                        closed_since = now
                    duration = now - closed_since
                    status = label + f" | Eyes not detected {duration:.1f}s"
                    if duration >= sleep_thresholds[threshold_idx] and now - last_alarm > 12:
                        speaker.say(random.choice(WAKE))
                        last_alarm = now
                if now - last_greeting > 35 and label == "Welcome, Owner":
                    speaker.say(random.choice(PHRASES))
                    last_greeting = now
                cv2.rectangle(frame, (x, y), (x+w, y+h), (75, 220, 120), 2)
                cv2.putText(frame, label, (x, max(28, y-12)), cv2.FONT_HERSHEY_SIMPLEX, .7, (75, 220, 120), 2)
            if len(faces) == 0:
                closed_since = None
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 88), (25, 25, 25), -1)
            cv2.putText(frame, status[:80], (16, 31), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
            cv2.putText(frame, f"R: Register | V: Voice | M: Mute | S: Alert {sleep_thresholds[threshold_idx]}s | Q: Quit", (16, 68), cv2.FONT_HERSHEY_SIMPLEX, .56, (190, 230, 255), 1)
            cv2.imshow("AI Face & Voice Assistant", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                if recognizer is None:
                    print("Install opencv-contrib-python for registration")
                else:
                    samples = []
                    enrolling = True
                    speaker.say("Look at the camera to register your face.")
            elif key == ord("v"):
                speaker.change_voice()
            elif key == ord("m"):
                speaker.muted = not speaker.muted
            elif key == ord("s"):
                threshold_idx = (threshold_idx + 1) % len(sleep_thresholds)
    finally:
        cam.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
