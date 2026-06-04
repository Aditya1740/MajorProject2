import os
import numpy as np
import torch
import torch.nn as nn

from config import RACES_MODEL_PATH


class PolicyNetwork(nn.Module):
    """
    Neural Scoring Network for RACES algorithm.
    Architecture: 6 -> 32 -> 16 -> 3 with ReLU activations.
    Total parameters: 787. Xavier uniform initialization.
    """
    def __init__(self, input_dim=6, hidden1=32, hidden2=16, output_dim=3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, output_dim),
            nn.Softmax(dim=-1)
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.network(x)


class MultiObjectiveReward:
    """
    Computes R(t) = lambda1*Q - lambda2*C - lambda3*P

    Q: detection quality (normalized confidence)
    C: computational cost (0.6*latency + 0.4*CPU, normalized)
    P: switching penalty (binary)
    """
    def __init__(self, lambda1=0.5, lambda2=0.3, lambda3=0.2):
        self.lambdas = [lambda1, lambda2, lambda3]

    def compute(self, confidence, latency, cpu_usage, switched,
                max_lat=300.0, max_cpu=100.0):
        Q = confidence
        C = 0.6 * (latency / max_lat) + 0.4 * (cpu_usage / max_cpu)
        P = 1.0 if switched else 0.0
        return self.lambdas[0] * Q - self.lambdas[1] * C - self.lambdas[2] * P

    def update_weights(self, new_weights):
        self.lambdas = list(new_weights)


class AdaptiveWeightController:
    """
    Dynamically adjusts reward weights via EMA-based triggers.

    Trigger conditions (from Table 3.1 of the report):
      - CPU > 80%   -> increase lambda2 (cost)
      - Conf < 0.5  -> increase lambda1 (quality)
      - Switch rate > 30% -> increase lambda3 (stability)
    """
    def __init__(self, alpha=0.1, eta=0.3):
        self.alpha = alpha
        self.eta = eta
        self.ema_cpu = 50.0
        self.ema_conf = 0.65
        self.ema_switch = 0.0
        self.base_weights = [0.5, 0.3, 0.2]

    def update(self, cpu, conf, switched):
        self.ema_cpu = (1 - self.alpha) * self.ema_cpu + self.alpha * cpu
        self.ema_conf = (1 - self.alpha) * self.ema_conf + self.alpha * conf
        sw = 1.0 if switched else 0.0
        self.ema_switch = (1 - self.alpha) * self.ema_switch + self.alpha * sw

        weights = list(self.base_weights)

        if self.ema_cpu > 80:
            excess = (self.ema_cpu - 80) / 80
            weights[1] += self.eta * excess

        if self.ema_conf < 0.5:
            deficit = (0.5 - self.ema_conf) / 0.5
            weights[0] += self.eta * deficit

        if self.ema_switch > 0.3:
            excess = (self.ema_switch - 0.3) / 0.3
            weights[2] += self.eta * excess

        total = sum(weights)
        return [w / total for w in weights]

    def get_ema_state(self):
        return {
            'ema_cpu': self.ema_cpu,
            'ema_conf': self.ema_conf,
            'ema_switch': self.ema_switch
        }


class RACESSwitcher:
    """
    Top-level orchestrator for the RACES model selection algorithm.
    Combines PolicyNetwork, MultiObjectiveReward, and AdaptiveWeightController.
    """
    def __init__(self):
        self.policy = PolicyNetwork()
        self.reward_fn = MultiObjectiveReward()
        self.weight_controller = AdaptiveWeightController()
        self.current_model_idx = 0
        self.scaler_mean = np.array([8.0, 0.65, 0.15, 15.0, 50.0, 80.0], dtype=np.float32)
        self.scaler_std = np.array([7.0, 0.15, 0.08, 8.0, 20.0, 40.0], dtype=np.float32)

        if os.path.exists(RACES_MODEL_PATH):
            self.load(RACES_MODEL_PATH)
        self.policy.eval()

    def _normalize(self, features):
        arr = np.array(features, dtype=np.float32)
        return (arr - self.scaler_mean) / (self.scaler_std + 1e-8)

    def select_model(self, features):
        feat_norm = self._normalize(features)
        feat_tensor = torch.FloatTensor(feat_norm).unsqueeze(0)

        with torch.no_grad():
            probs = self.policy(feat_tensor).squeeze().numpy()

        selected = int(np.argmax(probs))
        switched = selected != self.current_model_idx

        cpu = features[4]
        conf = features[1]
        new_weights = self.weight_controller.update(cpu, conf, switched)
        self.reward_fn.update_weights(new_weights)

        self.current_model_idx = selected
        return selected, probs.tolist()

    def save(self, path):
        torch.save({
            'policy_state': self.policy.state_dict(),
            'scaler_mean': self.scaler_mean,
            'scaler_std': self.scaler_std
        }, path)

    def load(self, path):
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        self.policy.load_state_dict(checkpoint['policy_state'])
        if checkpoint.get('scaler_mean') is not None:
            self.scaler_mean = checkpoint['scaler_mean']
        if checkpoint.get('scaler_std') is not None:
            self.scaler_std = checkpoint['scaler_std']
        self.policy.eval()

    def is_loaded(self):
        return True
