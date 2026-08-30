from gym_env import EvoRobotEnv
from stable_baselines3 import PPO
import numpy as np
import os

model_path = os.path.expanduser('~/evo_robot_ws/ppo_evo_robot.zip')
model = PPO.load(model_path)

env = EvoRobotEnv(goal=(3.0, 0.0))

n_episodes = 5
successes = 0

for ep in range(n_episodes):
    obs, _ = env.reset()
    total_reward = 0
    for step in range(200):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break
    final_dist = np.sqrt(obs[6]**2 + obs[7]**2)
    status = 'SUCCESS' if terminated else 'timeout'
    if terminated:
        successes += 1
    print(f'Episode {ep+1}: steps={step+1}, total_reward={total_reward:.2f}, '
          f'final_dist_to_goal={final_dist:.2f}, status={status}')

print(f'\nSuccess rate: {successes}/{n_episodes}')
env.close()
