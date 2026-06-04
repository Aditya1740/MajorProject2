import json
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from switching.train_switcher import generate_data
from switching.rule_based_switcher import RuleBasedSwitcher
from switching.xgboost_switcher import XGBoostSwitcher
from switching.races_switcher import RACESSwitcher
from config import XGBOOST_EVAL_PATH, RACES_EVAL_PATH


def run_comparison(n_test=1000):
    print("Generating test data...")
    X, y = generate_data(n_test)

    rule = RuleBasedSwitcher()
    xgb_sw = XGBoostSwitcher()
    races_sw = RACESSwitcher()

    results = {}
    for name, switcher in [('Rule-Based', rule), ('XGBoost', xgb_sw), ('RACES', races_sw)]:
        preds = []
        for feat in X:
            idx, _ = switcher.select_model(feat.tolist())
            preds.append(idx)
        preds = np.array(preds)
        acc = accuracy_score(y, preds)
        f1s = f1_score(y, preds, average=None, labels=[0, 1, 2])
        results[name] = {
            'accuracy': round(float(acc), 4),
            'f1_per_class': [round(float(f), 4) for f in f1s]
        }
        print(f"{name}: Accuracy={acc*100:.2f}%, F1={[round(float(f)*100,1) for f in f1s]}")

    return results


if __name__ == '__main__':
    run_comparison()
