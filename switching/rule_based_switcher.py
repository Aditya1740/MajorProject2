from config import LOW_CROWD_MAX, MEDIUM_CROWD_MAX


class RuleBasedSwitcher:
    def __init__(self):
        self.model_names = ['mobilenet_ssd', 'yolov5', 'yolov8']

    def select_model(self, features):
        person_count = features[0]

        if person_count <= LOW_CROWD_MAX:
            return 0, [1.0, 0.0, 0.0]
        elif person_count <= MEDIUM_CROWD_MAX:
            return 1, [0.0, 1.0, 0.0]
        else:
            return 2, [0.0, 0.0, 1.0]
