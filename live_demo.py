"""
Live webcam facial attractiveness scoring at ~1 FPS.
Uses MediaPipe for face detection + trained EfficientNet for scoring.

Usage:
  python live_demo.py
  python live_demo.py --model beauty_model.pth
"""

import sys
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
import mediapipe as mp


def build_model():
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(512, 1)
    return model


def main():
    model_path = sys.argv[1] if len(sys.argv) > 1 else "beauty_model.pth"

    # Device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # Load model
    model = build_model()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    print(f"Loaded model from {model_path}")

    # Transform (same as validation)
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    # Face detector
    face_detection = mp.tasks.vision.FaceDetector.create_from_options(
        mp.tasks.vision.FaceDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path="blaze_face_short_range.tflite"),
            min_detection_confidence=0.5,
        )
    )

    # Webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return

    print("Press 'q' to quit")

    last_score = None
    last_score_time = 0
    score_interval = 1.0  # ~1 FPS scoring

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        display = frame.copy()
        h, w = frame.shape[:2]
        now = time.time()

        # Detect faces
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        try:
            results = face_detection.detect(mp_image)
        except Exception:
            results = None

        if results and results.detections:
            det = results.detections[0]
            bbox = det.bounding_box

            x1 = max(0, bbox.origin_x)
            y1 = max(0, bbox.origin_y)
            x2 = min(w, x1 + bbox.width)
            y2 = min(h, y1 + bbox.height)

            # Add padding
            pad_w = int((x2 - x1) * 0.15)
            pad_h = int((y2 - y1) * 0.15)
            x1 = max(0, x1 - pad_w)
            y1 = max(0, y1 - pad_h)
            x2 = min(w, x2 + pad_w)
            y2 = min(h, y2 + pad_h)

            # Draw bounding box
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Score at ~1 FPS
            if now - last_score_time >= score_interval:
                face_crop = rgb[y1:y2, x1:x2]
                if face_crop.size > 0:
                    inp = transform(face_crop).unsqueeze(0).to(device)
                    with torch.no_grad():
                        score = model(inp).item()
                    # Clamp to valid range
                    last_score = max(1.0, min(5.0, score))
                    last_score_time = now

            # Display score
            if last_score is not None:
                score_text = f"Score: {last_score:.2f} / 5.0"
                # Background bar
                bar_width = int((last_score / 5.0) * 200)
                cv2.rectangle(display, (x1, y1 - 40), (x1 + 210, y1 - 5), (0, 0, 0), -1)
                cv2.rectangle(display, (x1 + 5, y1 - 35), (x1 + 5 + bar_width, y1 - 20), (0, 255, 0), -1)
                cv2.putText(display, score_text, (x1 + 5, y1 - 8),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow("Facial Attractiveness - Press Q to quit", display)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    face_detection.close()


if __name__ == "__main__":
    main()
