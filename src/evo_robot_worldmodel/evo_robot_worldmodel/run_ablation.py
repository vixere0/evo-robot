from gym_env import EvoRobotEnv
from gym_env_wm import EvoRobotEnvWithWorldModel
from stable_baselines3 import PPO
import numpy as np
import os

TIMESTEPS = 25000
GOAL = (3.0, 0.0)

def evaluate(model, env, n_episodes=5):
    successes = 0
    for ep in range(n_episodes):
        obs, _ = env.reset()
        for step in range(200):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
        if terminated:
            successes += 1
    return successes / n_episodes

print('=== Config A: Baseline PPO (no world model) ===')
env_a = EvoRobotEnv(goal=GOAL)
model_a = PPO('MlpPolicy', env_a, verbose=1, n_steps=256, batch_size=64, device='cpu')
model_a.learn(total_timesteps=TIMESTEPS)
success_a = evaluate(model_a, env_a)
print(f'Config A success rate: {success_a:.0%}')
model_a.save(os.path.expanduser('~/evo_robot_ws/ppo_baseline.zip'))
env_a.close()

print()
print('=== Config B: PPO + World Model augmented observation ===')
env_b = EvoRobotEnvWithWorldModel(goal=GOAL)
model_b = PPO('MlpPolicy', env_b, verbose=1, n_steps=256, batch_size=64, device='cpu')
model_b.learn(total_timesteps=TIMESTEPS)
success_b = evaluate(model_b, env_b)
print(f'Config B success rate: {success_b:.0%}')
model_b.save(os.path.expanduser('~/evo_robot_ws/ppo_worldmodel.zip'))
env_b.close()

print()
print('=== ABLATION RESULT ===')
print(f'Baseline (PPO only):        {success_a:.0%}')
print(f'PPO + World Model:          {success_b:.0%}')
