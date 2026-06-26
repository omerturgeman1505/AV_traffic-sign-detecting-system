# Traffic Sign Detection System

## Overview
This project implements a **Traffic Sign Detection and Classification system** for autonomous driving environments.

The system can detect traffic signs and road objects from:

- Images
- Videos
- Live camera

It combines **YOLOv8 object detection**, **traffic sign classification**, and **OCR** to identify speed limit signs and other road signs.

Detected objects are displayed with:

- Bounding boxes
- Labels
- Confidence scores
- Warning messages

All results are automatically saved.

---

# Technologies

- Python
- OpenCV
- YOLOv8 (Ultralytics)
- PyTorch
- HuggingFace Transformers
- EasyOCR

---

# Installation

## 1. Clone the repository

```bash
git clone https://github.com/omerturgeman1505/AV_traffic-sign-detecting-system.git
cd AV_traffic-sign-detecting-system
```

## 2. Setup Python Environment (Recommended)

> ⚠️ This project is tested with Python 3.9

### windows
```bash
py -3.9 -m venv venv
venv\Scripts\activate
```
#### macOS / Linux
```bash
python3.9 -m venv venv
source venv/bin/activate
```
## 3. Install dependencies

### windows
```bash
pip install -r requirements.txt
```
```bash
pip uninstall opencv-python-headless
pip uninstall opencv-python
pip install opencv-python
```
#### macOS / Linux
```bash
python3 -m pip install -r requirements.txt
```
```bash
python3 -m pip uninstall opencv-python-headless opencv-python -y
python3 -m pip install opencv-python
```

> ℹ️ `requirements.txt` pins `transformers==4.44.2` / `huggingface_hub==0.24.6`.
> Newer major versions (transformers 5.x) add strict config validation that breaks the
> pretrained GTSRB classifier, so keep these pins.
---

# Required Model

Place the traffic sign detection model in:

```
models/traffic_signs.pt
```

The YOLO model (`yolov8n.pt`) will download automatically on first run.

---

# Project Structure

```
AV_traffic-sign-detecting-system
│
├── main.py
├── models
│   └── traffic_signs.pt
│
├── inputs
│   ├── images
│   └── videos
│
├── outputs
│   ├── images
│   └── videos
│
└── README.md
```

---

# Running the Project

Run the program:

### windows
```bash
python main.py
```
### macOS
```bash
python3 main.py
```

Menu:

```
1 - Image detection
2 - Video detection
3 - Camera detection
0 - Exit
```

---

# Controls (Video Mode)

| Key | Action |
|-----|------|
| P | Pause / Resume |
| Q | Exit |
| ESC | Exit |

---

# Output

Detection results are automatically saved to:

```
outputs/images
outputs/videos
```
---

# Troubleshooting

### Python version issues
Make sure you are using **Python 3.9**.  
Newer versions (e.g. 3.12+) may cause compatibility issues with `torch` and `transformers`.

---

### macOS users
Use `python3` instead of `python`.

---

### OpenCV errors
If you encounter GUI issues, reinstall OpenCV:

```bash
pip uninstall opencv-python-headless opencv-python
pip install opencv-python

Each detection includes a bounding box, label, and confidence score.

---

# Author

**Omer Turgeman**

Developed as part of a **Software Development for Autonomous Vehicles course project**.
