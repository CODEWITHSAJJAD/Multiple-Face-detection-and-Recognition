================================================================================
                    FACE RECOGNITION SYSTEM
                         Documentation
================================================================================

================================================================================
1. PROJECT OVERVIEW
================================================================================

This is a complete Face Recognition System that uses deep learning for both
face detection and recognition.

Features:
- Real-time face detection using YuNet (DNN model)
- Face recognition using SFace (embedding-based)
- Multiple face detection per frame
- Runtime enrollment - add new people without restarting
- Persistent database - save/load enrolled faces
- High accuracy in various lighting conditions
- Fast performance with threaded capture

================================================================================
2. TECHNOLGY STACK
================================================================================

Detection Model:    YuNet (face_detection_yunet_2023mar.onnx)
Recognition Model: SFace (face_recognition_sface_2021dec.onnx)
Library:           OpenCV 4.x with DNN module
Language:          Python 3.x

================================================================================
3. HOW IT WORKS
================================================================================

A. FACE DETECTION (YuNet)
---------------------
- Uses deep neural network for face detection
- Returns bounding box + 5 facial landmarks
- Works with different angles and lighting
- Multiple faces per frame supported

B. FACE ALIGNMENT
---------------
- Uses 5 facial landmarks for face alignment
- Crops and normalizes face for recognition
- Makes system robust to pose variations

C. FACE RECOGNITION (SFace)
-----------------------
- Extracts 128-dimensional embedding vector
- Compares embeddings using cosine similarity
- Stores embeddings (not images) - privacy-friendly

D. DATABASE MANAGEMENT
---------------------
- Add persons at runtime with [A] key
- Enter name in terminal
- Save with [S] key or automatic save
- Delete with [D] key

================================================================================
4. INSTALLATION
================================================================================

Prerequisites:
- Python 3.7 or higher
- OpenCV 4.8+ with DNN module

Install OpenCV:
    pip install opencv-python

The required model files will be downloaded automatically on first run:
- face_detection_yunet_2023mar.onnx
- face_recognition_sface_2021dec.onnx

================================================================================
5. HOW TO RUN
================================================================================

Basic Usage:
    python main.py

Choose Mode:
    1. Webcam (live camera)
    2. Video file (from file)

Controls:
| Key | Action                    |
|-----|--------------------------|
| A   | Add new person          |
| D   | Delete person          |
| L   | List enrolled persons|
| S   | Save database        |
| Q   | Quit                 |

================================================================================
6. ADDING NEW PERSONS
================================================================================

Step 1: Run the system
    python main.py

Step 2: When face appears, press [A]

Step 3: Enter name in terminal
    Name for face #1: John

Step 4: Database saves automatically

Note: For better recognition, add the same person from multiple angles.

================================================================================
7. PROJECT STRUCTURE
================================================================================

Face detection/
├── main.py                      # Main program
├── face_detection.py            # FaceDetector class (YuNet)
├── face_recognition.py         # FaceRecognizer class (SFace)
├── download_models.py        # Model downloader
├── faces_dl.pkl              # Saved database
├── README.txt                # This file
├── README.md                # Markdown documentation
├── sample_videos/           # Test videos
│   ├── classroom.mp4
│   └── ...

Model files (auto-downloaded):
├── face_detection_yunet_2023mar.onnx
├── face_recognition_sface_2021dec.onnx

================================================================================
8. PERFORMANCE SETTINGS
================================================================================

In main.py, you can tune these parameters:

CAPTURE_WIDTH   = 640      # Frame width
CAPTURE_HEIGHT  = 480      # Frame height
RECOGNIZE_EVERY = 3         # Process every Nth frame (1=all, 3=faster)
CONF_THRESHOLD  = 0.55     # Detection confidence (lower=catch more)

================================================================================
9. TESTING RESULTS
================================================================================

Detection:
- Multiple faces in frame: ✓
- Different angles: ✓
- Various lighting: ✓

Recognition:
- Same person different frames: Recognized
- Unknown faces: Shown as "Unknown"
- Confidence percentage: Displayed

FPS Performance:
- Desktop with dedicated GPU: 30+ FPS
- Laptop: 15-25 FPS

================================================================================
10. LIMITATIONS
================================================================================

- Needs good lighting for best results
- Side profile faces may not be detected
- Recognition accuracy depends on enrollment quality
- Requires OpenCV with DNN module

================================================================================
11. KEYBOARD SHORTCUTS REFERENCE
================================================================================

    ┌────────────────────────────────────┐
    │  KEY  │  ACTION                    │
    ├──────┼────────────────────────────┤
    │  A    │  Add person to database    │
    │  D    │  Delete person from DB     │
    │  L    │  List all enrolled names │
    │  S    │  Save database to file    │
    │  Q    │  Quit application         │
    └────────────────────────────────────┘

================================================================================
12. TROUBLESHOOTING
================================================================================

Q: No faces detected
A: Check lighting, ensure face is visible in camera

Q: Recognition poor
A: Add more samples of the person from different angles

Q: Slow performance
A: Increase RECOGNIZE_EVERY in main.py (e.g., 5)

Q: Model files not downloading
A: Check internet connection, manually download from OpenCV GitHub

================================================================================
13. EDUCATIONAL VALUE (For University Project)
================================================================================

This project demonstrates:

1. Deep Learning in Computer Vision
   - YuNet uses CNN for detection
   - SFace uses embedding neural network

2. Face Alignment
   - Using facial landmarks for normalization

3. Embedding-based Recognition
   - 128-D feature vectors
   - Cosine similarity matching

4. Real-time Processing
   - Threaded frame capture
   - Throttled recognition for performance

5. Database Management
   - Runtime enrollment
   - Persistent storage

================================================================================
                           END OF DOCUMENTATION
================================================================================