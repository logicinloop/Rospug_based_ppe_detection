from __future__ import annotations

import math
import sys
import threading
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import nms
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

# ---------------------------------------------------------------------
# Paths for your laptop. Keep both original project folders unchanged.
# ---------------------------------------------------------------------
ROOT = Path(r"C:\Users\LENOVO\Desktop\ROSPug")
DROWSY_DIR = ROOT / "drowsiness"
PPE_DIR = ROOT / "mask_and_gloves"

DROWSY_CHECKPOINT = DROWSY_DIR / "artifacts" / "best_model.pt"
NORM_STATS = DROWSY_DIR / "artifacts" / "norm_stats.npz"
FACE_LANDMARKER = DROWSY_DIR / "face_landmarker.task"
PPE_CHECKPOINT = PPE_DIR / "best_model_v2.pth"

CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
FEATURE_INTERVAL_SEC = 0.20       # approximately 5 feature samples/second
PPE_INTERVAL_SEC = 1.0             # limit expensive PPE inference on CPU
FACE_RESET_AFTER_SEC = 2.0
FACE_LOST_WARNING_SEC = 5.0

CLASS_THRESHOLDS = {
    "with_mask": 0.65,
    "without_mask": 0.65,
    "mask_weared_incorrect": 0.35,
    "glove": 0.60,
    "no_glove": 0.65,
}

COLORS = {
    "with_mask": (0, 200, 0),
    "without_mask": (0, 0, 255),
    "mask_weared_incorrect": (0, 165, 255),
    "glove": (255, 120, 0),
    "no_glove": (180, 0, 180),
}

DEVICE = torch.device("cpu")
torch.set_num_threads(2)


def check_required_files() -> None:
    required = [
        DROWSY_DIR / "src" / "config.py",
        DROWSY_DIR / "src" / "model.py",
        DROWSY_DIR / "src" / "stream.py",
        DROWSY_DIR / "src" / "live_features.py",
        DROWSY_CHECKPOINT,
        NORM_STATS,
        FACE_LANDMARKER,
        PPE_DIR / "infer.py",
        PPE_CHECKPOINT,
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required files are missing:\n" + "\n".join(missing)
        )


def load_ppe_model():
    # This is the same checkpoint structure and Faster R-CNN architecture
    # used by the teammate's mask_and_gloves/infer.py.
    checkpoint = torch.load(
        PPE_CHECKPOINT, map_location=DEVICE, weights_only=False
    )
    classes = checkpoint["classes"]
    model = fasterrcnn_resnet50_fpn_v2(
        weights=None,
        weights_backbone=None,
        min_size=checkpoint["min_size"],
        max_size=checkpoint["max_size"],
    )
    model.roi_heads.box_predictor = FastRCNNPredictor(
        model.roi_heads.box_predictor.cls_score.in_features,
        len(classes) + 1,
    )
    model.load_state_dict(checkpoint["model"])
    model.to(DEVICE).eval()
    return model, classes


@torch.inference_mode()
def detect_ppe(frame: np.ndarray, model, classes):
    """Return boxes as (x1, y1, x2, y2, class_name, score)."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0)
    tensor = tensor.to(DEVICE)
    output = model([tensor])[0]

    boxes = output["boxes"]
    labels = output["labels"]
    scores = output["scores"]
    if scores.numel() == 0:
        return []

    thresholds = torch.tensor(
        [CLASS_THRESHOLDS.get(classes[int(label) - 1], 0.60)
         for label in labels.tolist()],
        device=scores.device,
    )
    keep = scores >= thresholds
    boxes, labels, scores = boxes[keep], labels[keep], scores[keep]
    if scores.numel() == 0:
        return []

    # Match the teammate's class-agnostic non-maximum suppression.
    keep = nms(boxes, scores, 0.5)
    boxes, labels, scores = boxes[keep], labels[keep], scores[keep]

    # Match the teammate's additional removal of nested same-class boxes.
    order = scores.argsort(descending=True).tolist()
    kept_indices = []
    for i in order:
        nested = False
        for j in kept_indices:
            if labels[i] != labels[j]:
                continue
            iw = (torch.minimum(boxes[i, 2], boxes[j, 2])
                  - torch.maximum(boxes[i, 0], boxes[j, 0])).clamp(min=0)
            ih = (torch.minimum(boxes[i, 3], boxes[j, 3])
                  - torch.maximum(boxes[i, 1], boxes[j, 1])).clamp(min=0)
            area_i = ((boxes[i, 2] - boxes[i, 0])
                      * (boxes[i, 3] - boxes[i, 1]))
            if (iw * ih / area_i.clamp(min=1)) > 0.7:
                nested = True
                break
        if not nested:
            kept_indices.append(i)

    result = []
    for i in kept_indices:
        x1, y1, x2, y2 = boxes[i].round().to(torch.int32).tolist()
        name = classes[int(labels[i]) - 1]
        result.append((x1, y1, x2, y2, name, float(scores[i])))
    return result



class RoboPugCamera:
    """Receive length-prefixed JPEG frames from the RoboPug relay."""

    def __init__(self, host="0.0.0.0", port=5001):
        import socket

        self.socket_module = socket
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind((host, port))
        self.server.listen(1)
        self.server.settimeout(1.0)
        self.client = None
        self.latest_frame = None
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.worker = threading.Thread(target=self._receive, daemon=True)
        self.worker.start()
        print(f"Waiting for RoboPug camera stream on {host}:{port}...")

    def isOpened(self):
        return True

    def _read_exact(self, count):
        data = bytearray()
        while len(data) < count and not self.stop_event.is_set():
            chunk = self.client.recv(count - len(data))
            if not chunk:
                raise ConnectionError("RoboPug camera disconnected")
            data.extend(chunk)
        if len(data) != count:
            raise ConnectionError("Camera stream stopped")
        return bytes(data)

    def _receive(self):
        import struct

        while not self.stop_event.is_set():
            try:
                if self.client is None:
                    try:
                        self.client, address = self.server.accept()
                    except self.socket_module.timeout:
                        continue
                    self.client.settimeout(10)
                    print(f"RoboPug camera connected: {address}")

                header = self._read_exact(4)
                length = struct.unpack("!I", header)[0]
                if length <= 0 or length > 10_000_000:
                    raise ValueError(f"Invalid JPEG frame size: {length}")

                payload = self._read_exact(length)
                frame = cv2.imdecode(
                    np.frombuffer(payload, dtype=np.uint8),
                    cv2.IMREAD_COLOR
                )
                if frame is not None:
                    with self.lock:
                        self.latest_frame = frame

            except Exception as exc:
                if not self.stop_event.is_set():
                    print(f"RoboPug camera stream error: {exc}")
                if self.client is not None:
                    try:
                        self.client.close()
                    except OSError:
                        pass
                self.client = None

    def read(self):
        with self.lock:
            if self.latest_frame is None:
                return False, None
            return True, self.latest_frame.copy()

    def release(self):
        self.stop_event.set()
        for sock in (self.client, self.server):
            if sock is not None:
                try:
                    sock.shutdown(self.socket_module.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    sock.close()
                except OSError:
                    pass
        self.worker.join(timeout=2)


class PPEWorker(threading.Thread):
    """Runs the slower PPE model in the background; webcam opens only once."""
    def __init__(self, model, classes):
        super().__init__(daemon=True)
        self.model = model
        self.classes = classes
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.frame_event = threading.Event()
        self.latest_frame = None
        self.latest_boxes = []
        self.latest_error = None
        self.last_inference = 0.0

    def submit(self, frame):
        with self.lock:
            self.latest_frame = frame.copy()
        self.frame_event.set()

    def snapshot(self):
        with self.lock:
            return list(self.latest_boxes), self.latest_error

    def run(self):
        while not self.stop_event.is_set():
            self.frame_event.wait(timeout=0.1)
            if self.stop_event.is_set():
                break
            if not self.frame_event.is_set():
                continue
            remaining = PPE_INTERVAL_SEC - (time.monotonic() - self.last_inference)
            if remaining > 0:
                # Avoid spinning while waiting for the next permitted inference.
                self.stop_event.wait(min(remaining, 0.1))
                continue

            self.frame_event.clear()
            with self.lock:
                frame = None if self.latest_frame is None else self.latest_frame.copy()
            if frame is None:
                continue

            try:
                boxes = detect_ppe(frame, self.model, self.classes)
                with self.lock:
                    self.latest_boxes = boxes
                    self.latest_error = None
            except Exception:
                with self.lock:
                    self.latest_error = traceback.format_exc()
            self.last_inference = time.monotonic()

    def stop(self):
        self.stop_event.set()
        self.frame_event.set()


def draw_ppe_boxes(frame, boxes):
    detected_classes = set()
    for x1, y1, x2, y2, name, score in boxes:
        detected_classes.add(name)
        color = COLORS.get(name, (255, 255, 0))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame, f"{name} {score:.2f}",
            (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
            0.5, color, 2, cv2.LINE_AA,
        )
    return detected_classes


def binary_drowsiness_probabilities(probs):
    # Matches the drowsiness project's realtime.py: neutral_low_vigilance
    # is folded into the drowsy-risk category.
    p_alert = float(probs.get("alert", 0.0))
    p_risk = (float(probs.get("neutral_low_vigilance", 0.0))
              + float(probs.get("drowsy", 0.0)))
    total = p_alert + p_risk
    if total <= 1e-9:
        return 0.5, 0.5
    return p_alert / total, p_risk / total


def main():
    check_required_files()

    # The drowsiness project's package is called src and lives in this folder.
    sys.path.insert(0, str(DROWSY_DIR))
    from src.config import WINDOW_SIZE
    from src.live_features import build_landmarker, compute_features
    from src.stream import DrowsinessDetector

    print("Device: CPU")
    print("Loading drowsiness model...")
    drowsiness = DrowsinessDetector(
        DROWSY_CHECKPOINT, NORM_STATS, device="cpu"
    )
    landmarker = build_landmarker(FACE_LANDMARKER)

    print("Loading mask-and-gloves model (best_model.pth)...")
    ppe_model, ppe_classes = load_ppe_model()
    print("PPE classes:", ppe_classes)

    ppe_worker = PPEWorker(ppe_model, ppe_classes)
    ppe_worker.start()

    cap = RoboPugCamera(host="0.0.0.0", port=5001)
    if not cap.isOpened():
        ppe_worker.stop()
        ppe_worker.join(timeout=2)
        landmarker.close()
        raise RuntimeError(
            f"Could not open webcam index {CAMERA_INDEX}. "
            "Close other camera apps or try CAMERA_INDEX = 1."
        )

    print("Both pipelines are running. Press q/ESC to quit; r resets drowsiness.")

    last_feature_time = 0.0
    last_face_time = None
    last_ear, last_mar = 0.28, 0.03
    probs = {"alert": 0.0, "neutral_low_vigilance": 0.0, "drowsy": 0.0}
    current_model_label = ""
    p_alert_bin, p_risk_bin = 0.5, 0.5
    latest_boxes = []
    ppe_error_shown = False
    fps_started = time.monotonic()
    fps_frames = 0
    fps_display = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if isinstance(cap, RoboPugCamera):
                    time.sleep(0.05)
                    continue
                print("Webcam frame could not be read; stopping.")
                break

            now = time.monotonic()
            fps_frames += 1
            elapsed = now - fps_started
            if elapsed >= 1.0:
                fps_display = fps_frames / elapsed
                fps_frames = 0
                fps_started = now

            # Send frames to the background PPE worker; it throttles inference.
            ppe_worker.submit(frame)
            latest_boxes, ppe_error = ppe_worker.snapshot()
            detected_classes = draw_ppe_boxes(frame, latest_boxes)

            # Match the original drowsiness pipeline's approximately 5 Hz samples.
            if now - last_feature_time >= FEATURE_INTERVAL_SEC:
                last_feature_time = now
                features = compute_features(landmarker, frame, max_width=640)

                if features["face_detected"]:
                    last_face_time = None
                    ear, mar = features["ear_mean"], features["mar"]
                    if math.isfinite(ear) and math.isfinite(mar):
                        last_ear, last_mar = ear, mar
                    else:
                        ear, mar = last_ear, last_mar
                else:
                    ear, mar = last_ear, last_mar
                    if last_face_time is None:
                        last_face_time = now
                    elif now - last_face_time >= FACE_RESET_AFTER_SEC:
                        drowsiness.reset()
                        last_face_time = now
                        current_model_label = ""
                        probs = {"alert": 0.0, "neutral_low_vigilance": 0.0,
                                 "drowsy": 0.0}
                        p_alert_bin, p_risk_bin = 0.5, 0.5

                prediction = drowsiness.push(ear, mar)
                if prediction is not None:
                    probs = prediction["probs"]
                    current_model_label = prediction["label_name"]
                    p_alert_bin, p_risk_bin = binary_drowsiness_probabilities(probs)

            face_lost_sec = 0.0 if last_face_time is None else now - last_face_time
            if drowsiness.buffer_fill < WINDOW_SIZE:
                drowsy_status = f"WARMING UP {drowsiness.buffer_fill}/{WINDOW_SIZE}"
                drowsy_color = (160, 160, 160)
            elif face_lost_sec >= FACE_LOST_WARNING_SEC:
                drowsy_status = "FACE LOST"
                drowsy_color = (0, 165, 255)
            elif p_risk_bin >= p_alert_bin:
                drowsy_status = "DROWSY / LOW VIGILANCE"
                drowsy_color = (0, 0, 255)
            else:
                drowsy_status = "ALERT"
                drowsy_color = (0, 200, 0)

            if "with_mask" in detected_classes:
                mask_status = "MASK DETECTED"
            elif "mask_weared_incorrect" in detected_classes:
                mask_status = "MASK WORN INCORRECTLY"
            elif "without_mask" in detected_classes:
                mask_status = "NO MASK DETECTED"
            else:
                mask_status = "MASK: NO DETECTION"

            if "glove" in detected_classes:
                glove_status = "GLOVE DETECTED"
            elif "no_glove" in detected_classes:
                glove_status = "NO GLOVE DETECTED"
            else:
                glove_status = "GLOVE: NO DETECTION"

            # Dashboard panel
            panel_height = 174
            cv2.rectangle(frame, (8, 8), (470, panel_height), (25, 25, 25), -1)
            lines = [
                ("INTEGRATED SAFETY MONITOR", (255, 255, 255)),
                (mask_status, (0, 220, 0) if "with_mask" in detected_classes
                 else (0, 165, 255)),
                (glove_status, (0, 220, 0) if "glove" in detected_classes
                 else (0, 165, 255)),
                (f"DROWSINESS: {drowsy_status}", drowsy_color),
                (f"Risk {p_risk_bin:.2f} | Alert {p_alert_bin:.2f} | FPS {fps_display:.1f}",
                 (220, 220, 220)),
                ("q/ESC: quit    r: reset drowsiness window", (200, 200, 200)),
            ]
            for i, (text, color) in enumerate(lines):
                cv2.putText(
                    frame, text, (18, 32 + i * 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52 if i else 0.60,
                    color, 2 if i < 4 else 1, cv2.LINE_AA,
                )

            if ppe_error and not ppe_error_shown:
                print("PPE inference error:\n", ppe_error)
                ppe_error_shown = True

            cv2.imshow("Integrated PPE + Drowsiness Demo", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                drowsiness.reset()
                last_face_time = None
                current_model_label = ""
                probs = {"alert": 0.0, "neutral_low_vigilance": 0.0,
                         "drowsy": 0.0}
                p_alert_bin, p_risk_bin = 0.5, 0.5
                print("Drowsiness sample window reset.")

    finally:
        cap.release()
        ppe_worker.stop()
        ppe_worker.join(timeout=3)
        cv2.destroyAllWindows()
        try:
            landmarker.close()
        except Exception:
            pass
        print("Integrated demo stopped.")


if __name__ == "__main__":
    main()

