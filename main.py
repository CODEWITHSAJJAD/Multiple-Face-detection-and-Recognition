"""
Face Recognition System — Main Entry Point
==========================================
Uses:
  • YuNet  (cv2.FaceDetectorYN)        — detection
  • SFace  (cv2.FaceRecognizerSF)      — recognition

Performance features:
  • Dedicated capture thread  → no frame grab blocking
  • Recognition every N frames → keeps display at full FPS
  • FPS counter overlay
"""

import cv2
import threading
import queue
import time

from face_detection import FaceDetector
from face_recognition import FaceRecognizer


# ─── Performance Tuning ───────────────────────────────────────────────────────
CAPTURE_WIDTH   = 640
CAPTURE_HEIGHT  = 480
RECOGNIZE_EVERY = 3        # Run recognition on every Nth frame (1 = every frame)
CONF_THRESHOLD  = 0.55     # YuNet detection confidence (lower = catch more faces)
# ─────────────────────────────────────────────────────────────────────────────


# ══════════════════════════════════════════════════════════════════════════════
#  Threaded Frame Grabber — decouples capture from processing
# ══════════════════════════════════════════════════════════════════════════════

class FrameGrabber(threading.Thread):
    """Continuously reads frames into a queue so the main loop never blocks."""

    def __init__(self, source):
        super().__init__(daemon=True)
        self.cap = cv2.VideoCapture(source)
        self._q = queue.Queue(maxsize=2)   # keep buffer tiny → always fresh
        self._stop_event = threading.Event()
        self.ok = self.cap.isOpened()

    def configure(self):
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAPTURE_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, 60)      # request high FPS
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1) # minimize hardware buffer lag

    def run(self):
        while not self._stop_event.is_set():
            ret, frame = self.cap.read()
            if not ret:
                break
            if not self._q.full():
                self._q.put(frame)

    def read(self):
        try:
            return True, self._q.get(timeout=0.5)
        except queue.Empty:
            return False, None

    def stop(self):
        self._stop_event.set()
        self.cap.release()


# ══════════════════════════════════════════════════════════════════════════════
#  HUD Overlay
# ══════════════════════════════════════════════════════════════════════════════

def draw_hud(frame, fps, db_count, mode="webcam"):
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # Top-left info box
    cv2.rectangle(overlay, (5, 5), (240, 65), (30, 30, 30), cv2.FILLED)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    cv2.putText(frame, f"FPS: {fps:.1f}",
                (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 100), 1, cv2.LINE_AA)
    cv2.putText(frame, f"DB: {db_count} person(s)",
                (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 255), 1, cv2.LINE_AA)

    # Bottom bar
    keys = "[A] Add  [D] Delete  [L] List  [S] Save  [Q] Quit"
    cv2.putText(frame, keys,
                (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

    return frame


# ══════════════════════════════════════════════════════════════════════════════
#  Core Processing Loop
# ══════════════════════════════════════════════════════════════════════════════

def run(source=0):
    detector   = FaceDetector(conf_threshold=CONF_THRESHOLD)
    recognizer = FaceRecognizer()

    grabber = FrameGrabber(source)
    if not grabber.ok:
        print("[!] Cannot open source:", source)
        return

    grabber.configure()
    grabber.start()

    print("\n" + "═" * 48)
    print("   Face Recognition System  —  Running")
    print("═" * 48)
    print(f"   [A] Add face     [D] Delete person")
    print(f"   [L] List names   [S] Save DB   [Q] Quit")
    print("═" * 48 + "\n")

    frame_idx   = 0
    cached_faces    = []
    cached_labels   = []

    # FPS measurement
    fps_counter = 0
    fps_time    = time.time()
    fps_display = 0.0

    while True:
        ret, frame = grabber.read()
        if not ret:
            break

        frame_idx += 1

        # ── Detection + Recognition (throttled) ────────────────────────────
        if frame_idx % RECOGNIZE_EVERY == 0:
            faces = detector.detect(frame)
            labels = []
            for face in faces:
                aligned = detector.get_aligned_face(frame, face)
                if recognizer.count() > 0:
                    name, conf_pct = recognizer.recognize(aligned)
                else:
                    name, conf_pct = "Unknown", 0.0
                labels.append((name, conf_pct))

            cached_faces  = faces
            cached_labels = labels

        # ── Draw ───────────────────────────────────────────────────────────
        display = FaceDetector.draw(frame, cached_faces, cached_labels)
        display = draw_hud(display, fps_display, recognizer.count())

        # ── FPS ────────────────────────────────────────────────────────────
        fps_counter += 1
        elapsed = time.time() - fps_time
        if elapsed >= 0.5:
            fps_display = fps_counter / elapsed
            fps_counter = 0
            fps_time    = time.time()

        cv2.imshow("Face Recognition", display)

        # ── Keyboard Input ─────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        elif key == ord('a'):
            # Grab a fresh frame for capturing
            _, snap = grabber.read()
            if snap is None:
                snap = frame
            snap_faces = detector.detect(snap)
            if not snap_faces:
                print("[!] No face detected — please look at the camera.")
            else:
                for i, face in enumerate(snap_faces):
                    aligned = detector.get_aligned_face(snap, face)
                    name = input(f"  Name for face #{i+1}: ").strip()
                    if not name:
                        name = f"Person_{recognizer.count() + 1}"
                    recognizer.add_person(aligned, name)
                recognizer.save()

        elif key == ord('d'):
            name = input("  Delete name: ").strip()
            if name:
                recognizer.remove_person(name)
                recognizer.save()

        elif key == ord('l'):
            names = recognizer.list_names()
            if names:
                print("  Enrolled:", ", ".join(names))
            else:
                print("  Database is empty.")

        elif key == ord('s'):
            recognizer.save()

    grabber.stop()
    cv2.destroyAllWindows()


# ══════════════════════════════════════════════════════════════════════════════
#  Entry Point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("""
╔══════════════════════════════╗
║     FACE RECOGNITION SYSTEM  ║
╠══════════════════════════════╣
║  1. Webcam                   ║
║  2. Video file               ║
╚══════════════════════════════╝""")

    choice = input("Choice [1/2]: ").strip()

    if choice == "1":
        run(source=0)
    elif choice == "2":
        path = input("Video file path: ").strip()
        run(source=path)
    else:
        print("[!] Invalid choice.")


if __name__ == "__main__":
    main()