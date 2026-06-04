import time
from models.mobilenet_ssd import MobileNetSSDDetector
from models.yolov5_detector import YOLOv5Detector
from models.yolov8_detector import YOLOv8Detector


class ModelManager:
    def __init__(self):
        print("Loading MobileNet-SSD...")
        self.mobilenet = MobileNetSSDDetector()
        print("Loading YOLOv5s...")
        self.yolov5 = YOLOv5Detector()
        print("Loading YOLOv8s...")
        self.yolov8 = YOLOv8Detector()

        self.models = [self.mobilenet, self.yolov5, self.yolov8]
        self.model_names = ['mobilenet_ssd', 'yolov5', 'yolov8']
        self.model_labels = ['MobileNet-SSD', 'YOLOv5s', 'YOLOv8s']
        self.current_index = 0
        print("All models loaded.")

    def detect(self, frame):
        start = time.time()
        detections = self.models[self.current_index].detect(frame)
        latency_ms = (time.time() - start) * 1000
        return detections, latency_ms

    def detect_with_model(self, frame, model_index):
        start = time.time()
        detections = self.models[model_index].detect(frame)
        latency_ms = (time.time() - start) * 1000
        return detections, latency_ms

    def set_model(self, index):
        if 0 <= index < len(self.models):
            self.current_index = index

    def get_current_name(self):
        return self.model_labels[self.current_index]

    def get_current_index(self):
        return self.current_index
