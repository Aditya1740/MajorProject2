import os
import json
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from config import N_TRAIN_SAMPLES, RACES_MODEL_PATH, RACES_EVAL_PATH
from switching.races_switcher import PolicyNetwork, MultiObjectiveReward, AdaptiveWeightController
from switching.train_switcher import generate_data


def compute_gradient_sensitivity(policy, X_test_tensor, n_classes=3):
    """Gradient-based feature sensitivity analysis."""
    policy.eval()
    sensitivities = np.zeros(X_test_tensor.shape[1])

    for i in range(len(X_test_tensor)):
        x = X_test_tensor[i:i+1].clone().requires_grad_(True)
        probs = policy(x)
        pred_class = probs.argmax(dim=1).item()
        policy.zero_grad()
        probs[0, pred_class].backward()
        sensitivities += x.grad.abs().squeeze().detach().numpy()

    sensitivities /= len(X_test_tensor)
    total = sensitivities.sum() + 1e-8
    return (sensitivities / total).tolist()


def train():
    os.makedirs('saved_models', exist_ok=True)
    print("Generating synthetic training data...")
    X, y = generate_data(N_TRAIN_SAMPLES)

    # Normalize
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-8
    X_norm = ((X - mean) / std).astype(np.float32)

    X_train, X_test, y_train, y_test = train_test_split(
        X_norm, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.LongTensor(y_train)
    X_test_t = torch.FloatTensor(X_test)
    y_test_t = torch.LongTensor(y_test)

    policy = PolicyNetwork()
    reward_fn = MultiObjectiveReward()
    weight_controller = AdaptiveWeightController()

    optimizer = torch.optim.Adam(policy.parameters(), lr=0.005)
    ce_loss_fn = nn.CrossEntropyLoss()

    n_episodes = 200
    batch_size = 64
    best_acc = 0.0
    best_state = None

    print("Training RACES policy network (200 episodes)...")
    for episode in range(n_episodes):
        policy.train()
        idx = np.random.permutation(len(X_train))

        for i in range(0, len(X_train), batch_size):
            batch_idx = idx[i:i + batch_size]
            batch_x = X_train_t[batch_idx]
            batch_y = y_train_t[batch_idx]

            probs = policy(batch_x)
            dist = torch.distributions.Categorical(probs)
            actions = dist.sample()

            # Compute per-sample rewards using average confidence as proxy
            batch_conf = batch_x[:, 1].detach().numpy() * 0.15 + 0.65
            batch_cpu = batch_x[:, 4].detach().numpy() * 20 + 50
            batch_lat = batch_x[:, 5].detach().numpy() * 40 + 80
            switched = (actions != batch_y).float().numpy()

            rewards = np.array([
                reward_fn.compute(
                    float(batch_conf[j]),
                    float(batch_lat[j]),
                    float(batch_cpu[j]),
                    bool(switched[j])
                )
                for j in range(len(batch_x))
            ], dtype=np.float32)

            rewards_t = torch.FloatTensor(rewards)
            advantage = rewards_t - rewards_t.mean()

            # Hybrid loss: 60% REINFORCE + 40% supervised cross-entropy
            rl_loss = -(dist.log_prob(actions) * advantage).mean()
            sup_loss = ce_loss_fn(probs, batch_y)
            loss = 0.6 * rl_loss + 0.4 * sup_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()

            # Update weight controller
            mean_cpu = float(batch_cpu.mean())
            mean_conf = float(batch_conf.mean())
            mean_switch = float(switched.mean())
            new_weights = weight_controller.update(mean_cpu, mean_conf, mean_switch > 0.5)
            reward_fn.update_weights(new_weights)

        # Evaluate
        policy.eval()
        with torch.no_grad():
            test_probs = policy(X_test_t)
        y_pred = test_probs.argmax(dim=1).numpy()
        acc = accuracy_score(y_test, y_pred)

        if (episode + 1) % 20 == 0:
            print(f"Episode {episode + 1}/200 | Accuracy: {acc * 100:.2f}%")

        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.clone() for k, v in policy.state_dict().items()}

    print(f"\nBest Accuracy: {best_acc * 100:.2f}%")

    # Restore best and save
    policy.load_state_dict(best_state)
    torch.save({
        'policy_state': best_state,
        'scaler_mean': mean.astype(np.float32),
        'scaler_std': std.astype(np.float32)
    }, RACES_MODEL_PATH)
    print(f"RACES model saved to {RACES_MODEL_PATH}")

    # Final evaluation
    policy.eval()
    with torch.no_grad():
        final_probs = policy(X_test_t).numpy()
    y_pred_final = np.argmax(final_probs, axis=1)
    final_acc = accuracy_score(y_test, y_pred_final)
    report = classification_report(y_test, y_pred_final, output_dict=True)
    cm = confusion_matrix(y_test, y_pred_final).tolist()

    feat_names = ['person_count', 'avg_confidence', 'frame_complexity',
                  'current_fps', 'cpu_usage', 'inference_time']
    sensitivities = compute_gradient_sensitivity(policy, X_test_t[:200])
    feat_sensitivity = {feat_names[i]: round(float(sensitivities[i]), 4) for i in range(6)}

    eval_results = {
        'accuracy': round(final_acc, 4),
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
        'feature_sensitivity': feat_sensitivity
    }

    with open(RACES_EVAL_PATH, 'w') as f:
        json.dump(eval_results, f, indent=2)

    print(f"RACES eval results saved to {RACES_EVAL_PATH}")
    print(f"Final RACES Accuracy: {final_acc * 100:.2f}%")
    return policy, eval_results


if __name__ == '__main__':
    train()
