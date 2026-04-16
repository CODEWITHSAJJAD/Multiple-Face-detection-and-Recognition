"""
Auto-download YuNet (detector) and SFace (recognizer) ONNX models.
Models are cached in the script directory so they are only downloaded once.
"""
import os
import urllib.request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODELS = {
    "face_detection_yunet_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx"
    ),
    "face_recognition_sface_2021dec.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_recognition_sface/face_recognition_sface_2021dec.onnx"
    ),
}


def _reporthook(count, block_size, total_size):
    downloaded = count * block_size
    if total_size > 0:
        pct = min(100, downloaded * 100 // total_size)
        bar = "█" * (pct // 5) + "░" * (20 - pct // 5)
        print(f"\r  [{bar}] {pct}%  ", end="", flush=True)


def ensure_models():
    """Ensure both models exist locally; download only if missing."""
    all_present = True
    for filename, url in MODELS.items():
        dest = os.path.join(BASE_DIR, filename)
        if not os.path.exists(dest):
            all_present = False
            print(f"[*] Downloading {filename} ...")
            try:
                urllib.request.urlretrieve(url, dest, reporthook=_reporthook)
                print()  # newline after progress bar
                print(f"[+] Saved → {dest}")
            except Exception as e:
                print(f"\n[!] Download failed: {e}")
                print(f"    Please manually download:\n    {url}")
                print(f"    and place it in: {BASE_DIR}")
    if all_present:
        pass  # silently OK
    return all_present


def model_path(filename):
    return os.path.join(BASE_DIR, filename)


if __name__ == "__main__":
    ensure_models()
    print("[✓] All models ready.")
