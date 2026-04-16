# Face Recognition System

## 1. Project Overview

A complete Face Recognition System using deep learning for both face detection and recognition.

### Features
- Real-time face detection using YuNet (DNN model)
- Face recognition using SFace (embedding-based)
- Multiple face detection per frame
- Runtime enrollment - add new people without restarting
- Persistent database - save/load enrolled faces
- High accuracy in various lighting conditions

---

## 2. Technology Stack

| Component | Technology |
|-----------|-------------|
| Detection Model | YuNet (face_detection_yunet_2023mar.onnx) |
| Recognition Model | SFace (face_recognition_sface_2021dec.onnx) |
| Library | OpenCV 4.x with DNN module |
| Language | Python 3.x |

---

## 3. How It Works

### A. Face Detection (YuNet)
- Uses deep neural network for face detection
- Returns bounding box + 5 facial landmarks
- Works with different angles and lighting

### B. Face Alignment
- Uses 5 facial landmarks for face alignment
- Crops and normalizes face for recognition

### C. Face Recognition (SFace)
- Extracts 128-dimensional embedding vector
- Compares embeddings using cosine similarity

### D. Database Management
- Add persons at runtime with [A] key
- Enter name in terminal
- Save with [S] key

---

## 4. Installation

### Prerequisites
- Python 3.7 or higher
- OpenCV 4.8+ with DNN module

### Install OpenCV
```bash
pip install opencv-python
```

The required model files will be downloaded automatically.

---

## 5. How to Run

### Basic Usage
```bash
python main.py
```

### Choose Mode
1. Webcam (live camera)
2. Video file

### Controls

| Key | Action |
|-----|--------|
| A | Add new person |
| D | Delete person |
| L | List enrolled persons |
| S | Save database |
| Q | Quit |

---

## 6. Adding New Persons

1. **Run the system**
   ```bash
   python main.py
   ```

2. **When face appears, press [A]**

3. **Enter name in terminal**
   ```
   Name for face #1: John
   ```

4. **Database saves automatically**

> **Note:** For better recognition, add the same person from multiple angles.

---

## 7. Project Structure

```
Face detection/
├── main.py                      # Main program
├── face_detection.py            # FaceDetector class (YuNet)
├── face_recognition.py         # FaceRecognizer class (SFace)
├── download_models.py          # Model downloader
├── faces_dl.pkl              # Saved database
├── README.txt
├── README.md
├── sample_videos/
│   ├── classroom.mp4
│   └── ...
```

---

## 8. Performance Settings

In `main.py`, you can tune these parameters:

```python
CAPTURE_WIDTH   = 640      # Frame width
CAPTURE_HEIGHT  = 480      # Frame height
RECOGNIZE_EVERY = 3        # Process every Nth frame
CONF_THRESHOLD  = 0.55     # Detection confidence
```

---

## 9. Testing Results

| Test | Result |
|------|--------|
| Multiple faces in frame | ✓ |
| Different angles | ✓ |
| Various lighting | ✓ |
| Unknown faces | "Unknown" shown |

**FPS Performance:**
- Desktop with GPU: 30+ FPS
- Laptop: 15-25 FPS

---

## 10. Limitations

- Needs good lighting for best results
- Side profile faces may not be detected
- Recognition accuracy depends on enrollment quality
- Requires OpenCV with DNN module

---

## 11. Keyboard Shortcuts

| Key | Action |
|-----|--------|
| A | Add person to database |
| D | Delete person from DB |
| L | List all enrolled names |
| S | Save database to file |
| Q | Quit application |

---

## 12. Troubleshooting

**Q: No faces detected**
> Check lighting, ensure face is visible in camera

**Q: Recognition poor**
> Add more samples of the person from different angles

**Q: Slow performance**
> Increase RECOGNIZE_EVERY in main.py (e.g., 5)

---

## 13. Educational Value (For University Project)

This project demonstrates:

1. **Deep Learning in Computer Vision**
   - YuNet uses CNN for detection
   - SFace uses embedding neural network

2. **Face Alignment**
   - Using facial landmarks for normalization

3. **Embedding-based Recognition**
   - 128-D feature vectors
   - Cosine similarity matching

4. **Real-time Processing**
   - Threaded frame capture
   - Throttled recognition for performance

5. **Database Management**
   - Runtime enrollment
   - Persistent storage

---

## License

This project is for educational purposes.

---

*End of Documentation*