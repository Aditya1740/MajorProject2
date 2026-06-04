import os
import pickle
import numpy as np

from config import XGBOOST_MODEL_PATH


class XGBoostSwitcher:
    """
    Gradient Boosting model switcher (sklearn GradientBoostingClassifier).
    Implements the same 6-feature, 3-class selection as described in the project report.
    """

    def __init__(self):
        self.model = None
        self.feature_names = [
            'person_count', 'avg_confidence', 'frame_complexity',
            'current_fps', 'cpu_usage', 'inference_time'
        ]
        pkl_path = XGBOOST_MODEL_PATH.replace('.json', '.pkl')
        if os.path.exists(pkl_path):
            self.load(pkl_path)

    def select_model(self, features):
        if self.model is None:
            from switching.rule_based_switcher import RuleBasedSwitcher
            return RuleBasedSwitcher().select_model(features)

        feat = np.array(features, dtype=np.float64).reshape(1, -1)
        probs = self.model.predict_proba(feat)[0]
        selected = int(np.argmax(probs))
        return selected, probs.tolist()

    def load(self, path):
        with open(path, 'rb') as f:
            self.model = pickle.load(f)

    def is_loaded(self):
        return self.model is not None
