import torch
import numpy as np
import cv2

from models.base_detector import BaseDetector


class YOLOv5Detector(BaseDetector):
    def __init__(self, confidence_threshold=0.3):
        super().__init__(confidence_threshold)
        self.name = "yolov5"
        self.load_model()

    def load_model(self):
        self.model = torch.hub.load(
            'ultralytics/yolov5', 'yolov5s',
            pretrained=True, verbose=False
        )
        self.model.conf = self.confidence_threshold
        self.model.classes = [0]
        self.model.eval()

    def detect(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.model(rgb, size=640)
        detections = results.xyxy[0].cpu().numpy()

        output = []
        for det in detections:
            x1, y1, x2, y2, conf, cls = det
            if int(cls) == 0 and conf >= self.confidence_threshold:
                output.append({
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'confidence': float(conf),
                    'label': 'person'
                })

        return output
