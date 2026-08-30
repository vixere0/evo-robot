import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import torch.nn as nn
import os
from gym_env import EvoRobotEnv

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

class EvoRobotEnvWithWorldModel(EvoRobotEnv):
    """Ablation: observation'a world model'in 1-adim-sonrasi tahminini ekler."""
    def __init__(self, goal=(3.0, 0.0), model_path='~/evo_robot_ws/dynamics_model.pt'):
        super().__init__(goal=goal)
        # observation_space genislet: 8 -> 11 (predicted x,y,yaw_z ekleniyor, mevcut action=0 varsayimiyla)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(11,), dtype=np.float32)
        self.wm = DynamicsModel()
        self.wm.load_state_dict(torch.load(os.path.expanduser(model_path)))
        self.wm.eval()
        self._last_action = [0.0, 0.0]

    def _augmented_obs(self, base_obs):
        x_in = torch.tensor([list(base_obs[:6]) + self._last_action], dtype=torch.float32)
        with torch.no_grad():
            pred = self.wm(x_in).numpy()[0]
        return np.concatenate([base_obs, pred]).astype(np.float32)

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self._last_action = [0.0, 0.0]
        return self._augmented_obs(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        self._last_action = [float(action[0]) * 0.5, float(action[1]) * 1.0]
        return self._augmented_obs(obs), reward, terminated, truncated, info
