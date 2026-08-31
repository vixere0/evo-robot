import json
import numpy as np
import torch
import torch.nn as nn
import os

LOG_PATH = os.path.expanduser('~/evo_robot_ws/experience_log_diverse.jsonl')
MODEL_PATH = os.path.expanduser('~/evo_robot_ws/dynamics_model.pt')

class DynamicsModel(nn.Module):
    def __init__(self, input_dim=8, hidden=64, output_dim=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, output_dim)
        )
    def forward(self, x):
        return self.net(x)

model = DynamicsModel()
model.load_state_dict(torch.load(MODEL_PATH))
model.eval()

entries = []
with open(LOG_PATH, 'r') as f:
    for line in f:
        entries.append(json.loads(line))

bands = {'low (0-0.3)': [], 'medium (0.3-0.6)': [], 'high (0.6-1.0)': []}

for e in entries:
    s = e['state']
    a = e['action']
    s_next = e['next_state']

    abs_ang = abs(a['angular_z'])
    if abs_ang < 0.01:
        continue

    x_in = torch.tensor([[s['x'], s['y'], s['yaw_z'], s['yaw_w'],
                           s['lin_vel'], s['ang_vel'],
                           a['linear_x'], a['angular_z']]], dtype=torch.float32)
    with torch.no_grad():
        pred = model(x_in).numpy()[0]
    real = np.array([s_next['x'], s_next['y'], s_next['yaw_z']])
    error = np.linalg.norm(pred - real)

    if abs_ang < 0.3:
        bands['low (0-0.3)'].append(error)
    elif abs_ang < 0.6:
        bands['medium (0.3-0.6)'].append(error)
    else:
        bands['high (0.6-1.0)'].append(error)

print('=== Self-Model v3: Turning Safety Analysis (diverse data) ===\n')
summary = {}
for band, errors in bands.items():
    if errors:
        mean_e = float(np.mean(errors))
        std_e = float(np.std(errors))
        print(f'{band:20s}: n={len(errors):5d}, mean_error={mean_e:.4f}, std={std_e:.4f}')
        summary[band] = {'n': len(errors), 'mean_error': mean_e, 'std_error': std_e}
    else:
        print(f'{band:20s}: no samples')

save_path = os.path.expanduser('~/evo_robot_ws/self_model_turning_safety.json')
with open(save_path, 'w') as f:
    json.dump(summary, f, indent=2)
print(f'\nSelf-model saved to {save_path}')

if summary:
    best_band = min(summary.items(), key=lambda kv: kv[1]['mean_error'])
    print(f'\nConclusion: The most predictable (safest) turning rate band is "{best_band[0]}"')
    print(f'with mean prediction error {best_band[1]["mean_error"]:.4f}.')
