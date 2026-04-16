"""
Face Detection using YuNet (OpenCV DNN).
- Robust to angle, scale, and lighting variations
- Supports multiple faces per frame
"""

import cv2
import numpy as np
from download_models import ensure_models, model_path

ensure_models()

YUNET_MODEL = model_path("face_detection_yunet_2023mar.onnx")


class FaceDetector:
    def __init__(self, input_size=(640, 480), conf_threshold=0.6, nms_threshold=0.3):
        """
        Args:
            input_size:      (width, height) of input frames
            conf_threshold:  Minimum detection confidence (0-1). Lower → catches more faces
            nms_threshold:   Non-max suppression overlap threshold
        """
        self.detector = cv2.FaceDetectorYN.create(
            YUNET_MODEL,
            "",
            input_size,
            score_threshold=conf_threshold,
            nms_threshold=nms_threshold,
            top_k=50,
        )
        self._input_size = input_size

    def set_input_size(self, width, height):
        """Call this if your frame resolution changes."""
        if (width, height) != self._input_size:
            self._input_size = (width, height)
            self.detector.setInputSize((width, height))

    def detect(self, frame):
        """
        Detect faces in a BGR frame.

        Returns:
            List of dicts with keys:
              'box'  -> (x, y, w, h) ints
              'conf' -> float 0-1
              'landmarks' -> 10 float values (5 keypoints × 2)
        """
        h, w = frame.shape[:2]
        self.set_input_size(w, h)

        _, raw = self.detector.detect(frame)

        faces = []
        if raw is None:
            return faces

        for det in raw:
            x, y, bw, bh = det[0:4]
            conf = float(det[14])
            landmarks = det[4:14].tolist()

            # Clamp to frame boundaries
            x = max(0, int(x))
            y = max(0, int(y))
            bw = min(int(bw), w - x)
            bh = min(int(bh), h - y)

            if bw > 0 and bh > 0:
                faces.append({
                    "box": (x, y, bw, bh),
                    "conf": conf,
                    "landmarks": landmarks,
                })

        return faces

    def get_aligned_face(self, frame, face_info, size=112):
        """
        Return a face crop suitable for SFace recognition.
        Uses the 5 facial landmarks to align the crop.
        """
        x, y, w, h = face_info["box"]
        landmarks = face_info["landmarks"]

        # Build a 1×15 array matching YuNet's output format for alignCrop
        det_row = np.array(
            [float(x), float(y), float(w), float(h)] + landmarks + [face_info["conf"]],
            dtype=np.float32,
        ).reshape(1, 15)

        try:
            aligned = cv2.FaceRecognizerSF.alignCrop(frame, det_row)
        except Exception:
            # Fallback: plain crop if alignment fails
            aligned = frame[y : y + h, x : x + w]

        return aligned

    @staticmethod
    def draw(frame, faces, labels=None):
        """
        Draw bounding boxes and optional labels on a copy of frame.
        Always prefixes the face index so unknown faces read "#1 Unknown".

        Args:
            faces:  list of face dicts from detect()
            labels: list of (name, conf_pct) tuples; optional
        """
        out = frame.copy()
        for i, face in enumerate(faces):
            x, y, w, h = face["box"]
            color = (0, 255, 0)   # default green

            if labels and i < len(labels):
                name, conf_pct = labels[i]
                is_unknown = (name == "Unknown")
                color = (0, 0, 255) if is_unknown else (0, 200, 0)
                # Always show face number prefix
                label = f"#{i + 1} {name}  {conf_pct:.0f}%"
            else:
                label = f"#{i + 1}"
                color = (0, 140, 255)  # orange while unrecognized

            cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)

            # Background pill for text readability
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
            )
            ty = max(y - 4, th + 6)
            cv2.rectangle(
                out,
                (x, ty - th - 4),
                (x + tw + 6, ty + 2),
                color,
                cv2.FILLED,
            )
            cv2.putText(
                out, label,
                (x + 3, ty - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA,
            )

        return out

    @staticmethod
    def highlight_face(frame, faces, active_index):
        """
        Return a frame where:
          • All faces are dimmed with their number shown
          • The active face is highlighted with a thick cyan border + label
        Used during the add-person workflow so the user clearly sees which
        face they are naming.
        """
        # Dim the whole frame slightly
        out = (frame * 0.55).astype(frame.dtype)

        for i, face in enumerate(faces):
            x, y, w, h = face["box"]

            if i == active_index:
                # Bright cyan thick box — clear spotlight
                color = (255, 220, 0)   # cyan-yellow
                thickness = 3
                label = f">> NAMING: Face #{i + 1} <<"
                font_scale = 0.75
                # Restore brightness inside the face box
                out[y:y+h, x:x+w] = frame[y:y+h, x:x+w]
            else:
                color = (120, 120, 120)
                thickness = 1
                label = f"#{i + 1}"
                font_scale = 0.5

            cv2.rectangle(out, (x, y), (x + w, y + h), color, thickness)

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            ty = max(y - 4, th + 6)
            cv2.rectangle(out, (x, ty - th - 4), (x + tw + 6, ty + 2), color, cv2.FILLED)
            cv2.putText(
                out, label, (x + 3, ty - 2),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                (0, 0, 0) if i == active_index else (200, 200, 200),
                1, cv2.LINE_AA,
            )

        # Bottom instruction banner
        h_frame = out.shape[0]
        instr = "Type the name in the terminal and press ENTER"
        cv2.putText(out, instr, (10, h_frame - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1, cv2.LINE_AA)

        return out