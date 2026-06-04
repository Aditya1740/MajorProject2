from abc import ABC, abstractmethod


class BaseDetector(ABC):
    def __init__(self, confidence_threshold=0.3):
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.name = "base"

    @abstractmethod
    def load_model(self):
        pass

    @abstractmethod
    def detect(self, frame):
        """
        Returns list of dicts: [{'bbox': [x1,y1,x2,y2], 'confidence': float, 'label': str}]
        """
        pass

    def is_loaded(self):
        return self.model is not None
