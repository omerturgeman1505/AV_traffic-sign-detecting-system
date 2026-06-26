import os
import re
import time
import cv2
import easyocr
import torch
from PIL import Image
from pathlib import Path
from dataclasses import dataclass
from ultralytics import YOLO
from transformers import AutoImageProcessor, AutoModelForImageClassification

# =========================
# CONFIG
# =========================
GENERAL_MODEL_PATH = "yolov8n.pt"
SIGN_DETECTOR_PATH = "models/traffic_signs.pt"
CLASSIFIER_MODEL_ID = "bazyl/gtsrb-model"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}

ROAD_OBJECTS = {"person", "car", "bus", "truck", "bicycle", "motorcycle"}
VALID_SPEED_VALUES = {"20", "30", "50", "60", "70", "80", "100", "120"}

GENERAL_CONF = 0.35
SIGN_CONF = 0.20
IOU_SKIP_THRESHOLD = 0.45
MIN_CROP_SIZE = 20
CROP_PADDING_RATIO = 0.12
UNKNOWN_SIGN_THRESHOLD = 0.55

DISPLAY_MAX_WIDTH = 1280
DISPLAY_MAX_HEIGHT = 720
YOLO_IMGSZ = 640

GTSRB_LABELS = {
    0: "speed limit 20",
    1: "speed limit 30",
    2: "speed limit 50",
    3: "speed limit 60",
    4: "speed limit 70",
    5: "speed limit 80",
    6: "end of speed limit 80",
    7: "speed limit 100",
    8: "speed limit 120",
    9: "no passing",
    10: "no passing for vehicles over 3.5 tons",
    11: "priority at next intersection",
    12: "priority road",
    13: "yield",
    14: "stop",
    15: "no entry",
    16: "vehicles over 3.5 tons prohibited",
    17: "no entry",
    18: "general caution",
    19: "dangerous curve left",
    20: "dangerous curve right",
    21: "double curve",
    22: "bumpy road",
    23: "slippery road",
    24: "road narrows on the right",
    25: "road work",
    26: "traffic signals",
    27: "pedestrians",
    28: "children crossing",
    29: "bicycles crossing",
    30: "beware of ice/snow",
    31: "wild animals crossing",
    32: "end of all speed and passing limits",
    33: "turn right ahead",
    34: "turn left ahead",
    35: "ahead only",
    36: "go straight or right",
    37: "go straight or left",
    38: "keep right",
    39: "keep left",
    40: "roundabout mandatory",
    41: "end of no passing",
    42: "end of no passing for vehicles over 3.5 tons",
}

# =========================
# LOGGING
# =========================
def log(level, msg):
    print(f"[{level}] {msg}")


# =========================
# HELPERS
# =========================
def ensure_output_dirs():
    Path("outputs/images").mkdir(parents=True, exist_ok=True)
    Path("outputs/videos").mkdir(parents=True, exist_ok=True)


def normalize_label(label: str) -> str:
    label = str(label).lower().strip().replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", label)


def clean_sign_label(label: str) -> str:
    label = normalize_label(label)

    if "stop" in label:
        return "stop"
    if "yield" in label:
        return "yield"
    if "children" in label:
        return "children crossing"
    if "pedestrian" in label:
        return "pedestrians"
    if "entry" in label and "no" in label:
        return "no entry"

    m = re.search(r"\b(20|30|50|60|70|80|100|120)\b", label)
    return f"speed limit {m.group(1)}" if m else label


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def draw_label(img, text, x, y, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.58
    thickness = 2

    (w, h), _ = cv2.getTextSize(text, font, scale, thickness)
    top = max(0, y - h - 10)

    cv2.rectangle(img, (x, top), (x + w + 10, y), color, -1)
    cv2.putText(
        img,
        text,
        (x + 5, y - 5),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def draw_box(frame, box, label, conf, color, extra_message=None):
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    draw_label(frame, f"{label} {conf:.2f}", x1, y1, color)

    if extra_message:
        draw_label(frame, extra_message, x1, max(20, y1 - 28), color)


def padded_crop(frame, box, ratio=CROP_PADDING_RATIO):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    px, py = int(bw * ratio), int(bh * ratio)

    x1 = max(0, x1 - px)
    y1 = max(0, y1 - py)
    x2 = min(w, x2 + px)
    y2 = min(h, y2 + py)

    return frame[y1:y2, x1:x2], (x1, y1, x2, y2)


def fit_to_screen(image, max_width=DISPLAY_MAX_WIDTH, max_height=DISPLAY_MAX_HEIGHT):
    h, w = image.shape[:2]
    if h == 0 or w == 0:
        return image

    scale = min(max_width / w, max_height / h, 1.0)
    new_w, new_h = int(w * scale), int(h * scale)

    if new_w == w and new_h == h:
        return image

    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def open_window(window_name, frame):
    display = fit_to_screen(frame)
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.imshow(window_name, display)


def is_window_closed(window_name):
    try:
        return cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def show_image(window_name, image, save_path=None):
    try:
        open_window(window_name, image)

        while True:
            key = cv2.waitKey(50) & 0xFF

            if key in (ord("q"), 27, 13, 32):  # q / esc / enter / space
                break

            if is_window_closed(window_name):
                break

        cv2.destroyAllWindows()

    except cv2.error as e:
        log("WARN", f"cv2.imshow failed: {e}")
        if save_path:
            try:
                os.startfile(save_path)
            except Exception as ex:
                log("WARN", f"Could not open saved image automatically: {ex}")


def get_object_message(object_name: str):
    name = normalize_label(object_name)

    if name == "person":
        return "WARNING: Pedestrian detected"
    if name == "bicycle":
        return "WARNING: Bicycle detected"
    if name in {"car", "bus", "truck"}:
        return "Vehicle detected"
    if name == "stop":
        return "WARNING: Stop sign ahead"
    if name == "traffic signals":
        return "Traffic light detected"

    return None


# =========================
# MODELS
# =========================
@dataclass
class Models:
    general: YOLO
    sign: YOLO
    processor: AutoImageProcessor
    classifier: AutoModelForImageClassification
    device: str
    ocr: easyocr.Reader


def load_models() -> Models:
    if not os.path.exists(SIGN_DETECTOR_PATH):
        raise FileNotFoundError(f"Missing sign detector model: {SIGN_DETECTOR_PATH}")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    log("INFO", "Loading models...")
    models = Models(
        general=YOLO(GENERAL_MODEL_PATH),
        sign=YOLO(SIGN_DETECTOR_PATH),
        processor=AutoImageProcessor.from_pretrained(CLASSIFIER_MODEL_ID),
        classifier=AutoModelForImageClassification.from_pretrained(CLASSIFIER_MODEL_ID).to(device).eval(),
        device=device,
        ocr=easyocr.Reader(["en"], gpu=torch.cuda.is_available())
    )
    log("INFO", "All models loaded.")
    return models


# =========================
# CLASSIFICATION
# =========================
def crop_variants(crop):
    variants = [crop]

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    eq = cv2.equalizeHist(gray)
    variants.append(cv2.cvtColor(eq, cv2.COLOR_GRAY2BGR))

    sharpen_kernel = torch.tensor(
        [[0, -1, 0], [-1, 5, -1], [0, -1, 0]],
        dtype=torch.float32
    ).numpy()
    variants.append(cv2.filter2D(crop, -1, sharpen_kernel))

    return variants


def predict_probs(crop, models: Models):
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    inputs = models.processor(images=img, return_tensors="pt").to(models.device)

    with torch.no_grad():
        logits = models.classifier(**inputs).logits
        return torch.softmax(logits, dim=-1)[0]


def classify_crop(crop, models: Models):
    variants = crop_variants(crop)
    probs_sum = None

    for variant in variants:
        probs = predict_probs(variant, models)
        probs_sum = probs if probs_sum is None else probs_sum + probs

    probs_avg = probs_sum / len(variants)
    cls_id = int(torch.argmax(probs_avg).item())
    conf = float(probs_avg[cls_id].item())
    label = clean_sign_label(GTSRB_LABELS.get(cls_id, f"class {cls_id}"))

    if conf < UNKNOWN_SIGN_THRESHOLD:
        return "traffic sign", conf

    return label, conf


def read_speed_limit(crop, models: Models):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    for text in models.ocr.readtext(gray, detail=0):
        digits = re.sub(r"\D", "", str(text))
        if digits in VALID_SPEED_VALUES:
            return digits
    return None


# =========================
# FRAME PROCESSING
# =========================
def process_frame(frame, models: Models):
    output = frame.copy()
    classified_sign_boxes = []

    general_res = models.general.predict(
        frame,
        conf=GENERAL_CONF,
        imgsz=YOLO_IMGSZ,
        verbose=False
    )[0]

    sign_res = models.sign.predict(
        frame,
        conf=SIGN_CONF,
        imgsz=YOLO_IMGSZ,
        verbose=False
    )[0]

    # 1) קודם כל: sign detector + classifier
    for box in sign_res.boxes:
        det_conf = float(box.conf[0].item())
        raw_box = tuple(map(int, box.xyxy[0].tolist()))

        crop, draw_coords = padded_crop(frame, raw_box)
        if crop.size == 0 or min(crop.shape[:2]) < MIN_CROP_SIZE:
            continue

        label, cls_conf = classify_crop(crop, models)

        if label.startswith("speed limit") or label == "traffic sign":
            speed = read_speed_limit(crop, models)
            if speed:
                label = f"speed limit {speed}"

        final_conf = max(det_conf, cls_conf)
        classified_sign_boxes.append(draw_coords)

        draw_box(
            output,
            draw_coords,
            label,
            final_conf,
            (0, 255, 0),
            get_object_message(label)
        )
        log("DETECTION", f"SIGN -> {label} ({final_conf:.2f})")

    # 2) אחר כך: stop sign מהמודל הכללי, רק אם לא חופף לתמרור שכבר סווג
    for box in general_res.boxes:
        cls_id = int(box.cls[0].item())
        label = normalize_label(general_res.names[cls_id])
        conf = float(box.conf[0].item())
        coords = tuple(map(int, box.xyxy[0].tolist()))

        if label != "stop sign":
            continue

        if any(iou(coords, used) > IOU_SKIP_THRESHOLD for used in classified_sign_boxes):
            continue

        draw_box(
            output,
            coords,
            "stop",
            conf,
            (0, 255, 0),
            get_object_message("stop")
        )
        log("DETECTION", f"SIGN -> stop ({conf:.2f})")

    # 3) road objects
    for box in general_res.boxes:
        cls_id = int(box.cls[0].item())
        label = normalize_label(general_res.names[cls_id])

        if label not in ROAD_OBJECTS:
            continue

        conf = float(box.conf[0].item())
        coords = tuple(map(int, box.xyxy[0].tolist()))

        draw_box(
            output,
            coords,
            label,
            conf,
            (0, 0, 255),
            get_object_message(label)
        )
        log("DETECTION", f"OBJECT -> {label} ({conf:.2f})")

    return output


# =========================
# RUNNERS
# =========================
def run_image(path, models: Models, show_result=True):
    frame = cv2.imread(path)
    if frame is None:
        log("ERROR", "Could not open image")
        return

    result = process_frame(frame, models)

    ensure_output_dirs()
    save_path = f"outputs/images/{Path(path).stem}_detected.jpg"
    cv2.imwrite(save_path, result)
    log("INFO", f"Saved -> {save_path}")

    if show_result:
        show_image("Image Detection", result, save_path)


def run_video(path, models: Models, show_live=True):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        log("ERROR", "Could not open video")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0:
        video_fps = 25.0

    ensure_output_dirs()
    save_path = f"outputs/videos/{Path(path).stem}_detected.mp4"

    writer = cv2.VideoWriter(
        save_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        video_fps,
        (width, height)
    )

    paused = False
    last_result = None
    window_name = "Traffic Sign Video"
    window_created = False

    log("INFO", "Video started. Press 'p' to pause/resume, 'q' or Esc to quit.")

    while True:
        if show_live and window_created and is_window_closed(window_name):
            break

        if not paused:
            ret, frame = cap.read()
            if not ret:
                log("INFO", "End of video")
                break

            start = time.time()
            result = process_frame(frame, models)
            elapsed = time.time() - start
            processing_fps = int(1 / elapsed) if elapsed > 0 else 0

            cv2.putText(
                result,
                f"Processing FPS: {processing_fps}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )

            writer.write(result)
            last_result = result

            if show_live:
                open_window(window_name, result)
                window_created = True

        key = cv2.waitKey(30 if show_live else 1) & 0xFF

        if key in (ord("q"), 27):
            break
        if key == ord("p"):
            paused = not paused

        if show_live and window_created and is_window_closed(window_name):
            break

    cap.release()
    writer.release()

    if show_live:
        cv2.destroyAllWindows()

    log("INFO", f"Saved -> {save_path}")

    if not show_live and last_result is not None:
        show_image("Last Video Frame", last_result, save_path)


def run_camera(models: Models):
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        log("ERROR", "Could not open camera")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 20.0

    ensure_output_dirs()
    save_path = "outputs/videos/camera_detected.mp4"

    writer = cv2.VideoWriter(
        save_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    window_name = "Traffic Sign Camera"
    window_created = False

    log("INFO", "Camera started. Press 'q' or Esc to quit.")

    while True:
        if window_created and is_window_closed(window_name):
            break

        ret, frame = cap.read()
        if not ret:
            log("ERROR", "Camera read failed")
            break

        start = time.time()
        result = process_frame(frame, models)
        elapsed = time.time() - start
        processing_fps = int(1 / elapsed) if elapsed > 0 else 0

        cv2.putText(
            result,
            f"Processing FPS: {processing_fps}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2
        )

        writer.write(result)
        open_window(window_name, result)
        window_created = True

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break

        if window_created and is_window_closed(window_name):
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    log("INFO", f"Saved -> {save_path}")


# =========================
# MENU
# =========================
def main():
    try:
        models = load_models()
    except Exception as e:
        log("ERROR", str(e))
        return

    while True:
        print("\n==============================")
        print("Traffic Sign Detection System")
        print("==============================")
        print("1. Image")
        print("2. Video")
        print("3. Camera")
        print("0. Exit")
        print("==============================")

        choice = input("Choose option: ").strip()

        if choice == "0":
            break

        elif choice == "1":
            path = input("Enter image path: ").strip().strip('"')
            if not os.path.exists(path):
                log("WARN", "File not found")
                continue

            ext = Path(path).suffix.lower()
            if ext not in IMAGE_EXTENSIONS:
                log("WARN", "Unsupported image type")
                continue

            run_image(path, models, show_result=True)

        elif choice == "2":
            path = input("Enter video path: ").strip().strip('"')
            if not os.path.exists(path):
                log("WARN", "File not found")
                continue

            ext = Path(path).suffix.lower()
            if ext not in VIDEO_EXTENSIONS:
                log("WARN", "Unsupported video type")
                continue

            run_video(path, models, show_live=True)

        elif choice == "3":
            run_camera(models)

        else:
            log("WARN", "Invalid option")


if __name__ == "__main__":
    main()