import json
import numpy as np
import torch
import torch.nn as nn
import os

LOG_PATH = os.path.expanduser('~/evo_robot_ws/experience_log.jsonl')

# Veriyi yükle
entries = []
with open(LOG_PATH, 'r') as f:
    for line in f:
        entries.append(json.loads(line))

print(f'Loaded {len(entries)} entries')

# (state_t, action_t) -> state_t+1 çiftleri oluştur
X, Y = [], []
for i in range(len(entries) - 1):
    s = entries[i]['state']
    a = entries[i]['action']
    s_next = entries[i+1]['state']
    x_in = [s['x'], s['y'], s['yaw_z'], s['yaw_w'], s['lin_vel'], s['ang_vel'],
            a['linear_x'], a['angular_z']]
    y_out = [s_next['x'], s_next['y'], s_next['yaw_z']]
    X.append(x_in)
    Y.append(y_out)

X = np.array(X, dtype=np.float32)
Y = np.array(Y, dtype=np.float32)
print(f'Training pairs: {X.shape[0]}, input dim: {X.shape[1]}, output dim: {Y.shape[1]}')

X_t = torch.tensor(X)
Y_t = torch.tensor(Y)

# Basit MLP dynamics model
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
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

EPOCHS = 200
for epoch in range(EPOCHS):
    optimizer.zero_grad()
    pred = model(X_t)
    loss = loss_fn(pred, Y_t)
    loss.backward()
    optimizer.step()
    if epoch % 20 == 0:
        print(f'Epoch {epoch}: loss = {loss.item():.6f}')

print(f'Final loss: {loss.item():.6f}')

save_path = os.path.expanduser('~/evo_robot_ws/dynamics_model.pt')
torch.save(model.state_dict(), save_path)
print(f'Model saved to {save_path}')
