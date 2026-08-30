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
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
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

# Rastgele 5 örnek seç, gerçek ile tahmini karşılaştır
np.random.seed(42)
idxs = np.random.choice(len(entries) - 1, 5, replace=False)

for i in idxs:
    s = entries[i]['state']
    a = entries[i]['action']
    s_next = entries[i+1]['state']

    x_in = torch.tensor([[s['x'], s['y'], s['yaw_z'], s['yaw_w'],
                           s['lin_vel'], s['ang_vel'],
                           a['linear_x'], a['angular_z']]], dtype=torch.float32)

    with torch.no_grad():
        pred = model(x_in).numpy()[0]

    real = [s_next['x'], s_next['y'], s_next['yaw_z']]

    print(f'--- Sample {i} (action: lin={a["linear_x"]:.2f}, ang={a["angular_z"]:.2f}) ---')
    print(f'  Real:      x={real[0]:.4f}, y={real[1]:.4f}, yaw_z={real[2]:.4f}')
    print(f'  Predicted: x={pred[0]:.4f}, y={pred[1]:.4f}, yaw_z={pred[2]:.4f}')
    print(f'  Error:     x={abs(real[0]-pred[0]):.4f}, y={abs(real[1]-pred[1]):.4f}, yaw_z={abs(real[2]-pred[2]):.4f}')
