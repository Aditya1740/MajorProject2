import os
import json
import pickle
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from config import N_TRAIN_SAMPLES, XGBOOST_MODEL_PATH, XGBOOST_EVAL_PATH


def generate_data(n=N_TRAIN_SAMPLES):
    np.random.seed(42)
    person_count = np.random.randint(0, 25, n)
    avg_conf = np.clip(np.random.normal(0.65, 0.15, n), 0.1, 0.99)
    frame_complexity = np.clip(np.random.normal(0.15, 0.08, n), 0.01, 0.5)
    fps = np.clip(np.random.normal(15, 8, n), 1, 60)
    cpu = np.clip(np.random.normal(50, 20, n), 5, 100)
    latency = np.clip(np.random.normal(80, 40, n), 10, 300)

    X = np.column_stack([person_count, avg_conf, frame_complexity, fps, cpu, latency])
    y = np.where(person_count <= 3, 0, np.where(person_count <= 8, 1, 2))

    for i in range(n):
        pc = person_count[i]
        if pc <= 3 and frame_complexity[i] > 0.25 and cpu[i] < 70:
            if np.random.rand() < 0.3:
                y[i] = 1
        elif 7 <= pc <= 8 and avg_conf[i] < 0.6:
            if np.random.rand() < 0.4:
                y[i] = 2
        elif 4 <= pc <= 8 and cpu[i] > 85:
            if np.random.rand() < 0.3:
                y[i] = 0
        elif pc >= 9 and cpu[i] > 90 and fps[i] < 5:
            if np.random.rand() < 0.5:
                y[i] = 1

    return X.astype(np.float32), y.astype(int)


def train():
    os.makedirs('saved_models', exist_ok=True)
    print("Generating training data...")
    X, y = generate_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    feature_names = [
        'person_count', 'avg_confidence', 'frame_complexity',
        'current_fps', 'cpu_usage', 'inference_time'
    ]

    print("Training Gradient Boosting classifier...")
    model = GradientBoostingClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        verbose=1
    )
    model.fit(X_train, y_train)

    pkl_path = XGBOOST_MODEL_PATH.replace('.json', '.pkl')
    with open(pkl_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved to {pkl_path}")

    probs = model.predict_proba(X_test)
    y_pred = np.argmax(probs, axis=1)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred).tolist()

    raw_imp = model.feature_importances_
    total = raw_imp.sum() + 1e-8
    feat_imp = {feature_names[i]: round(float(raw_imp[i] / total), 4) for i in range(len(feature_names))}

    eval_results = {
        'accuracy': round(acc, 4),
        'confusion_matrix': cm,
        'precision': [
            round(report['0']['precision'], 4),
            round(report['1']['precision'], 4),
            round(report['2']['precision'], 4)
        ],
        'recall': [
            round(report['0']['recall'], 4),
            round(report['1']['recall'], 4),
            round(report['2']['recall'], 4)
        ],
        'f1': [
            round(report['0']['f1-score'], 4),
            round(report['1']['f1-score'], 4),
            round(report['2']['f1-score'], 4)
        ],
        'feature_importance': feat_imp
    }

    with open(XGBOOST_EVAL_PATH, 'w') as f:
        json.dump(eval_results, f, indent=2)

    print(f"\nAccuracy: {acc * 100:.2f}%")
    print(f"Eval results saved to {XGBOOST_EVAL_PATH}")
    return model, eval_results


if __name__ == '__main__':
    train()
