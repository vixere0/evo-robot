import torch
import torch.nn as nn
import numpy as np
import os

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

class CounterfactualReasoner:
    def __init__(self, model_path='~/evo_robot_ws/dynamics_model.pt'):
        self.model = DynamicsModel()
        self.model.load_state_dict(torch.load(os.path.expanduser(model_path)))
        self.model.eval()

    def predict_next(self, state, action):
        """state: [x,y,yaw_z,yaw_w,lin_vel,ang_vel], action: [linear_x, angular_z]"""
        x_in = torch.tensor([state + action], dtype=torch.float32)
        with torch.no_grad():
            pred = self.model(x_in).numpy()[0]
        return pred  # [x_next, y_next, yaw_z_next]

    def compare_actions(self, state, actual_action, goal, candidate_actions=None):
        """Gercekte alinan aksiyon ile alternatif aksiyonlari kiyasla.
        Hangisi hedefe daha cok yaklastirirdi?"""
        if candidate_actions is None:
            candidate_actions = [
                [0.5, 0.0], [0.5, 0.5], [0.5, -0.5],
                [0.2, 0.0], [-0.5, 0.0], [0.0, 1.0], [0.0, -1.0]
            ]

        results = []
        actual_next = self.predict_next(state, actual_action)
        actual_dist = np.sqrt((goal[0]-actual_next[0])**2 + (goal[1]-actual_next[1])**2)
        results.append({'action': actual_action, 'is_actual': True,
                         'predicted_pos': actual_next[:2].tolist(),
                         'dist_to_goal': float(actual_dist)})

        for a in candidate_actions:
            next_s = self.predict_next(state, a)
            dist = np.sqrt((goal[0]-next_s[0])**2 + (goal[1]-next_s[1])**2)
            results.append({'action': a, 'is_actual': False,
                             'predicted_pos': next_s[:2].tolist(),
                             'dist_to_goal': float(dist)})

        results.sort(key=lambda r: r['dist_to_goal'])
        best = results[0]
        actual_rank = next(i for i, r in enumerate(results) if r['is_actual'])

        return {
            'actual_action': actual_action,
            'actual_dist_to_goal': float(actual_dist),
            'best_action': best['action'],
            'best_dist_to_goal': best['dist_to_goal'],
            'actual_was_best': actual_rank == 0,
            'actual_rank': actual_rank,
            'regret': float(actual_dist - best['dist_to_goal']),
        }
