import numpy as np
import cv2
from ultralytics import YOLO

from models.base_detector import BaseDetector


class YOLOv8Detector(BaseDetector):
    def __init__(self, confidence_threshold=0.3):
        super().__init__(confidence_threshold)
        self.name = "yolov8"
        self.load_model()

    def load_model(self):
        self.model = YOLO('yolov8s.pt')

    def detect(self, frame):
        results = self.model(
            frame,
            conf=self.confidence_threshold,
            classes=[0],
            verbose=False
        )

        output = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                conf = float(box.conf[0].cpu().numpy())
                output.append({
                    'bbox': [x1, y1, x2, y2],
                    'confidence': conf,
                    'label': 'person'
                })

        return output
