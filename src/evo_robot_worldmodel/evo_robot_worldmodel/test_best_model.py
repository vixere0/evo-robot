from gym_env import EvoRobotEnv
from stable_baselines3 import PPO
import numpy as np
import os

model_path = os.path.expanduser('~/evo_robot_ws/best_model/best_model.zip')
model = PPO.load(model_path)
env = EvoRobotEnv(goal=(3.0, 0.0))

n_episodes = 10
successes = 0

for ep in range(n_episodes):
    obs, _ = env.reset()
    for step in range(200):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    status = 'SUCCESS' if terminated else 'timeout'
    if terminated:
        successes += 1
    print(f'Episode {ep+1}: steps={step+1}, status={status}')

print(f'\nSuccess rate: {successes}/{n_episodes} = {successes/n_episodes:.0%}')
env.close()
