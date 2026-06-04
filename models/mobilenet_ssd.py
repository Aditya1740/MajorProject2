import torch
import torchvision
import torchvision.transforms as T
import numpy as np
import cv2

from models.base_detector import BaseDetector


class MobileNetSSDDetector(BaseDetector):
    def __init__(self, confidence_threshold=0.3):
        super().__init__(confidence_threshold)
        self.name = "mobilenet_ssd"
        self.device = torch.device('cpu')
        self.transform = T.Compose([
            T.ToTensor(),
        ])
        self.load_model()

    def load_model(self):
        self.model = torchvision.models.detection.ssdlite320_mobilenet_v3_large(
            weights=torchvision.models.detection.SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
        )
        self.model.eval()
        self.model.to(self.device)

    def detect(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_tensor = self.transform(rgb).unsqueeze(0).to(self.device)

        with torch.no_grad():
            predictions = self.model(img_tensor)

        results = []
        pred = predictions[0]
        boxes = pred['boxes'].cpu().numpy()
        scores = pred['scores'].cpu().numpy()
        labels = pred['labels'].cpu().numpy()

        for box, score, label in zip(boxes, scores, labels):
            if label == 1 and score >= self.confidence_threshold:
                x1, y1, x2, y2 = box.astype(int)
                results.append({
                    'bbox': [x1, y1, x2, y2],
                    'confidence': float(score),
                    'label': 'person'
                })

        return results
