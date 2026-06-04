import cv2
import numpy as np
import psutil
import time


class FeatureExtractor:
    def __init__(self):
        self._fps_counter = 0
        self._fps_timer = time.time()
        self._current_fps = 0.0
        self._inference_time = 0.0

    def update_fps(self):
        self._fps_counter += 1
        now = time.time()
        elapsed = now - self._fps_timer
        if elapsed >= 1.0:
            self._current_fps = self._fps_counter / elapsed
            self._fps_counter = 0
            self._fps_timer = now

    def set_inference_time(self, ms):
        self._inference_time = ms

    def get_fps(self):
        return self._current_fps

    def compute_frame_complexity(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        return float(np.sum(edges > 0)) / (frame.shape[0] * frame.shape[1])

    def extract(self, frame, detections):
        person_count = len(detections)

        confidences = [d['confidence'] for d in detections]
        avg_confidence = float(np.mean(confidences)) if confidences else 0.0

        frame_complexity = self.compute_frame_complexity(frame)

        current_fps = self._current_fps
        cpu_usage = psutil.cpu_percent(interval=None)
        inference_time = self._inference_time

        return [
            person_count,
            avg_confidence,
            frame_complexity,
            current_fps,
            cpu_usage,
            inference_time
        ]
