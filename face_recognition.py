"""
Face Recognition using SFace (OpenCV DNN).
- Embedding-based: stores 128-D float vectors (not raw images)
- Recognition via cosine similarity → robust to lighting + angle
- Supports adding new persons at runtime and persistence via pickle
"""

import os
import pickle
import cv2
import numpy as np
from download_models import ensure_models, model_path

ensure_models()

SFACE_MODEL = model_path("face_recognition_sface_2021dec.onnx")

# ─── Tunable thresholds ───────────────────────────────────────────────────────
# Cosine similarity: 1.0 = perfect match. Lower → more liberal matching.
COSINE_THRESHOLD = 0.363   # SFace paper recommended value
# L2 distance (alternative kept for reference, not used by default)
L2_THRESHOLD = 1.128
# ─────────────────────────────────────────────────────────────────────────────


class FaceRecognizer:
    def __init__(self, db_path=None):
        base = os.path.dirname(os.path.abspath(__file__))
        self.db_path = db_path or os.path.join(base, "faces_dl.pkl")

        self.recognizer = cv2.FaceRecognizerSF.create(SFACE_MODEL, "")

        # {person_id (int): {"name": str, "embeddings": [np.ndarray, ...]}}
        self.persons = {}
        self._next_id = 1

        self.load()

    # ── Embedding ─────────────────────────────────────────────────────────────

    def _embed(self, aligned_face):
        """Compute a normalised 128-D embedding from an aligned face crop."""
        feature = self.recognizer.feature(aligned_face)
        return feature  # already L2-normalised by SFace

    # ── Database Management ───────────────────────────────────────────────────

    def add_person(self, aligned_face, name):
        """
        Add one face sample for a person.
        Multiple samples → averaged embedding for robustness.
        """
        emb = self._embed(aligned_face)

        # Find existing person by name (case-insensitive)
        pid = None
        for k, v in self.persons.items():
            if v["name"].lower() == name.lower():
                pid = k
                break

        if pid is None:
            pid = self._next_id
            self._next_id += 1
            self.persons[pid] = {"name": name, "embeddings": []}

        self.persons[pid]["embeddings"].append(emb)
        print(f"[+] Added sample for '{name}' (total: {len(self.persons[pid]['embeddings'])})")

    def remove_person(self, name):
        """Remove a person by name."""
        for pid, data in list(self.persons.items()):
            if data["name"].lower() == name.lower():
                del self.persons[pid]
                print(f"[-] Removed '{name}'")
                return True
        print(f"[!] Person '{name}' not found.")
        return False

    def count(self):
        return len(self.persons)

    def list_names(self):
        return [v["name"] for v in self.persons.values()]

    # ── Recognition ──────────────────────────────────────────────────────────

    def recognize(self, aligned_face):
        """
        Compare face against all enrolled persons.

        Returns:
            (name, confidence_pct)
            name = "Unknown" if no match exceeds threshold
            confidence_pct = 0-100 float
        """
        if not self.persons:
            return "Unknown", 0.0

        query_emb = self._embed(aligned_face)

        best_name = "Unknown"
        best_score = -1.0

        for pid, data in self.persons.items():
            embeddings = data["embeddings"]
            if not embeddings:
                continue

            # Compare query against every stored sample, take best
            for stored_emb in embeddings:
                score = self.recognizer.match(
                    query_emb, stored_emb, cv2.FaceRecognizerSF_FR_COSINE
                )
                if score > best_score:
                    best_score = score
                    if score >= COSINE_THRESHOLD:
                        best_name = data["name"]
                    else:
                        best_name = "Unknown"

        # Map cosine similarity [COSINE_THRESHOLD, 1.0] → [0, 100] %
        if best_score >= COSINE_THRESHOLD:
            conf_pct = (best_score - COSINE_THRESHOLD) / (1.0 - COSINE_THRESHOLD) * 100.0
        else:
            conf_pct = best_score / COSINE_THRESHOLD * 40.0  # show partial score for unknown

        return best_name, round(conf_pct, 1)

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self):
        data = {
            "persons": self.persons,
            "next_id": self._next_id,
        }
        with open(self.db_path, "wb") as f:
            pickle.dump(data, f)
        print(f"[+] Database saved → {self.db_path} ({self.count()} persons)")

    def load(self):
        if not os.path.exists(self.db_path):
            return
        try:
            with open(self.db_path, "rb") as f:
                data = pickle.load(f)
            self.persons = data.get("persons", {})
            self._next_id = data.get("next_id", len(self.persons) + 1)
            print(f"[+] Loaded {self.count()} persons from database.")
        except Exception as e:
            print(f"[!] Could not load database: {e}. Starting fresh.")
            self.persons = {}
            self._next_id = 1