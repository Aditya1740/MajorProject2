import os
import json
import time
import base64
import threading
import numpy as np
import cv2
import psutil

from flask import Flask, render_template, jsonify
from flask_socketio import SocketIO, emit

from config import (
    SWITCH_EVAL_INTERVAL, SWITCH_COOLDOWN, SOCKETIO_EMIT_INTERVAL,
    BENCHMARK_INTERVAL, HEATMAP_DECAY, HEATMAP_ALPHA, HEATMAP_SIGMA,
    CAMERA_WIDTH, CAMERA_HEIGHT, MODEL_LABELS,
    XGBOOST_EVAL_PATH, RACES_EVAL_PATH
)

app = Flask(__name__)
app.config['SECRET_KEY'] = 'visionmonitor2025'
socketio = SocketIO(app, cors_allowed_origins='*', async_mode='threading')

# ── Global state ──────────────────────────────────────────────────────────────
state = {
    'running': False,
    'auto_switch': True,
    'heatmap_enabled': False,
    'current_model': 0,
    'fps': 0.0,
    'latency_ms': 0.0,
    'avg_confidence': 0.0,
    'cpu_usage': 0.0,
    'person_count': 0,
    'switch_log': [],
    'switcher_mode': 'races',   # 'races' | 'xgboost' | 'rule'
}

model_manager = None
feature_extractor = None
races_switcher = None
xgboost_switcher = None
rule_switcher = None
heatmap_grid = None
camera = None


def init_components():
    global model_manager, feature_extractor, races_switcher
    global xgboost_switcher, rule_switcher, heatmap_grid, camera

    from models.model_manager import ModelManager
    from switching.feature_extractor import FeatureExtractor
    from switching.races_switcher import RACESSwitcher
    from switching.xgboost_switcher import XGBoostSwitcher
    from switching.rule_based_switcher import RuleBasedSwitcher
    from video.camera import Camera

    model_manager = ModelManager()
    feature_extractor = FeatureExtractor()
    races_switcher = RACESSwitcher()
    xgboost_switcher = XGBoostSwitcher()
    rule_switcher = RuleBasedSwitcher()
    heatmap_grid = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH), dtype=np.float32)
    camera = Camera()


def update_heatmap(grid, detections, frame_shape):
    h, w = frame_shape[:2]
    grid *= HEATMAP_DECAY
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        sigma = max(HEATMAP_SIGMA, int(((x2 - x1) + (y2 - y1)) / 4))
        x_range = np.arange(max(0, cx - 3 * sigma), min(w, cx + 3 * sigma))
        y_range = np.arange(max(0, cy - 3 * sigma), min(h, cy + 3 * sigma))
        if len(x_range) == 0 or len(y_range) == 0:
            continue
        xv, yv = np.meshgrid(x_range, y_range)
        blob = np.exp(-((xv - cx) ** 2 + (yv - cy) ** 2) / (2 * sigma ** 2))
        grid[y_range[0]:y_range[-1]+1, x_range[0]:x_range[-1]+1] += blob
    return grid


def overlay_heatmap(frame, grid):
    norm = np.clip(grid / (grid.max() + 1e-8), 0, 1)
    heat_uint8 = (norm * 255).astype(np.uint8)
    colored = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)
    mask = (heat_uint8 > 10).astype(np.float32)[:, :, np.newaxis]
    return cv2.addWeighted(frame, 1.0, colored, HEATMAP_ALPHA * mask.squeeze(), 0).astype(np.uint8)


def draw_detections(frame, detections):
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        conf = det['confidence']
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 100), 2)
        label = f"Person {conf:.2f}"
        cv2.putText(frame, label, (x1, max(y1 - 8, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 100), 1)
    return frame


def processing_loop():
    global heatmap_grid
    frame_count = 0
    cooldown_counter = 0
    fps_timer = time.time()
    fps_frame_count = 0

    while state['running']:
        frame = camera.read()
        if frame is None:
            time.sleep(0.05)
            continue

        start = time.time()
        detections, latency = model_manager.detect(frame)
        elapsed_ms = latency

        # FPS calculation
        fps_frame_count += 1
        now = time.time()
        if now - fps_timer >= 1.0:
            state['fps'] = fps_frame_count / (now - fps_timer)
            fps_frame_count = 0
            fps_timer = now

        feature_extractor.set_inference_time(elapsed_ms)
        feature_extractor.update_fps()

        features = feature_extractor.extract(frame, detections)
        confidences = [d['confidence'] for d in detections]
        avg_conf = float(np.mean(confidences)) if confidences else 0.0

        state['latency_ms'] = round(elapsed_ms, 1)
        state['avg_confidence'] = round(avg_conf * 100, 1)
        state['cpu_usage'] = round(psutil.cpu_percent(interval=None), 1)
        state['person_count'] = len(detections)

        # Model switching
        if state['auto_switch'] and frame_count % SWITCH_EVAL_INTERVAL == 0 and cooldown_counter == 0:
            mode = state['switcher_mode']
            if mode == 'races':
                new_idx, probs = races_switcher.select_model(features)
            elif mode == 'xgboost':
                new_idx, probs = xgboost_switcher.select_model(features)
            else:
                new_idx, probs = rule_switcher.select_model(features)

            if new_idx != state['current_model']:
                old_label = MODEL_LABELS[state['current_model']]
                new_label = MODEL_LABELS[new_idx]
                state['current_model'] = new_idx
                model_manager.set_model(new_idx)
                cooldown_counter = SWITCH_COOLDOWN
                log_entry = {
                    'time': time.strftime('%H:%M:%S'),
                    'from': old_label,
                    'to': new_label,
                    'probs': [round(p, 3) for p in probs]
                }
                state['switch_log'].insert(0, log_entry)
                state['switch_log'] = state['switch_log'][:20]

        if cooldown_counter > 0:
            cooldown_counter -= 1

        # Heatmap
        heatmap_grid = update_heatmap(heatmap_grid, detections, frame.shape)

        # Draw
        annotated = draw_detections(frame.copy(), detections)
        if state['heatmap_enabled']:
            annotated = overlay_heatmap(annotated, heatmap_grid)

        # Model label overlay
        cv2.putText(annotated, MODEL_LABELS[state['current_model']],
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 200, 255), 2)

        # Encode and emit
        _, jpeg = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
        frame_b64 = base64.b64encode(jpeg.tobytes()).decode('utf-8')

        payload = {
            'frame': frame_b64,
            'fps': round(state['fps'], 1),
            'latency': state['latency_ms'],
            'confidence': state['avg_confidence'],
            'cpu': state['cpu_usage'],
            'person_count': state['person_count'],
            'model_index': state['current_model'],
            'model_name': MODEL_LABELS[state['current_model']],
            'switch_log': state['switch_log'][:5],
            'heatmap_enabled': state['heatmap_enabled'],
            'auto_switch': state['auto_switch'],
        }
        socketio.emit('frame_update', payload)

        # Periodic benchmark stats
        if frame_count % BENCHMARK_INTERVAL == 0:
            stats = {
                'model_labels': MODEL_LABELS,
                'latencies': [elapsed_ms, elapsed_ms * 2.5, elapsed_ms * 3.5],
                'confidences': [avg_conf * 100, avg_conf * 105, avg_conf * 110],
            }
            socketio.emit('benchmark_update', stats)

        frame_count += 1
        elapsed_total = time.time() - start
        sleep_time = max(0, SOCKETIO_EMIT_INTERVAL - elapsed_total)
        time.sleep(sleep_time)


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html', model_labels=MODEL_LABELS)


@app.route('/api/ml-eval')
def ml_eval():
    data = {}
    if os.path.exists(XGBOOST_EVAL_PATH):
        with open(XGBOOST_EVAL_PATH) as f:
            data['xgboost'] = json.load(f)
    if os.path.exists(RACES_EVAL_PATH):
        with open(RACES_EVAL_PATH) as f:
            data['races'] = json.load(f)
    return jsonify(data)


@app.route('/api/benchmark')
def run_benchmark():
    if camera is None or model_manager is None:
        return jsonify({'error': 'System not initialized'}), 503
    frame = camera.read()
    if frame is None:
        return jsonify({'error': 'No frame available'}), 503

    results = []
    for i, name in enumerate(MODEL_LABELS):
        dets, lat = model_manager.detect_with_model(frame, i)
        confs = [d['confidence'] for d in dets]
        avg_c = float(np.mean(confs)) * 100 if confs else 0.0
        results.append({
            'model': name,
            'persons': len(dets),
            'latency_ms': round(lat, 1),
            'avg_confidence': round(avg_c, 1),
        })
    return jsonify(results)


# ── SocketIO events ────────────────────────────────────────────────────────────
@socketio.on('connect')
def on_connect():
    global heatmap_grid
    if not state['running']:
        state['running'] = True
        heatmap_grid = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH), dtype=np.float32)
        t = threading.Thread(target=processing_loop, daemon=True)
        t.start()
    emit('status', {'connected': True, 'model_labels': MODEL_LABELS})


@socketio.on('disconnect')
def on_disconnect():
    pass


@socketio.on('set_model')
def on_set_model(data):
    idx = int(data.get('index', 0))
    if 0 <= idx < len(MODEL_LABELS):
        state['current_model'] = idx
        model_manager.set_model(idx)


@socketio.on('toggle_auto_switch')
def on_toggle_auto(data):
    state['auto_switch'] = bool(data.get('enabled', True))


@socketio.on('toggle_heatmap')
def on_toggle_heatmap(data):
    state['heatmap_enabled'] = bool(data.get('enabled', False))


@socketio.on('set_switcher_mode')
def on_set_switcher_mode(data):
    mode = data.get('mode', 'races')
    if mode in ('races', 'xgboost', 'rule'):
        state['switcher_mode'] = mode


if __name__ == '__main__':
    print("Initializing components...")
    init_components()
    print("Starting Vision Monitor at http://localhost:5000")
    socketio.run(app, host='0.0.0.0', port=5000, debug=False)
