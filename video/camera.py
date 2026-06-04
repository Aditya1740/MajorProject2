import cv2
from config import CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_INDEX


class Camera:
    def __init__(self):
        self.cap = None
        self.open()

    def open(self):
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    def read(self):
        if self.cap is None or not self.cap.isOpened():
            self.open()
        ret, frame = self.cap.read()
        if not ret:
            return None
        return frame

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def is_opened(self):
        return self.cap is not None and self.cap.isOpened()
