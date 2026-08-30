import json
import numpy as np
import torch
import torch.nn as nn
import os

LOG_PATH = os.path.expanduser('~/evo_robot_ws/experience_log.jsonl')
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

# Aksiyonu 3 kategoriye ayır: düz gitme, sağa dönüş, sola dönüş
categories = {'straight': [], 'turn_left': [], 'turn_right': [], 'stopped': []}

for i in range(len(entries) - 1):
    s = entries[i]['state']
    a = entries[i]['action']
    s_next = entries[i+1]['state']

    x_in = torch.tensor([[s['x'], s['y'], s['yaw_z'], s['yaw_w'],
                           s['lin_vel'], s['ang_vel'],
                           a['linear_x'], a['angular_z']]], dtype=torch.float32)
    with torch.no_grad():
        pred = model(x_in).numpy()[0]
    real = np.array([s_next['x'], s_next['y'], s_next['yaw_z']])
    error = np.linalg.norm(pred - real)

    if abs(a['linear_x']) < 0.01 and abs(a['angular_z']) < 0.01:
        categories['stopped'].append(error)
    elif a['angular_z'] > 0.1:
        categories['turn_left'].append(error)
    elif a['angular_z'] < -0.1:
        categories['turn_right'].append(error)
    else:
        categories['straight'].append(error)

print('=== Self-Model: Prediction Error by Action Type ===')
print('(Higher error = less predictable / potentially less "safe" behavior)\n')
for cat, errors in categories.items():
    if errors:
        print(f'{cat:12s}: n={len(errors):5d}, mean_error={np.mean(errors):.4f}, max_error={np.max(errors):.4f}')
    else:
        print(f'{cat:12s}: no samples')
