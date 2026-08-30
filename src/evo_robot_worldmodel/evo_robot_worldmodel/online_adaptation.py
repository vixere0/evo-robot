from gym_env import EvoRobotEnv
from stable_baselines3 import PPO
import numpy as np
import json
import os

GOAL = (3.0, 0.0)
TOTAL_TIMESTEPS = 30000
EVAL_INTERVAL = 3000
EVAL_EPISODES = 5

def evaluate(model, env, n_episodes=EVAL_EPISODES):
    successes = 0
    total_steps = 0
    total_reward = 0
    for ep in range(n_episodes):
        obs, _ = env.reset()
        ep_reward = 0
        for step in range(200):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_reward += reward
            if terminated or truncated:
                break
        total_steps += step + 1
        total_reward += ep_reward
        if terminated:
            successes += 1
    return {
        'success_rate': successes / n_episodes,
        'avg_steps': total_steps / n_episodes,
        'avg_reward': total_reward / n_episodes,
    }

env = EvoRobotEnv(goal=GOAL)
model = PPO('MlpPolicy', env, verbose=0, n_steps=256, batch_size=64, device='cpu')

history = []
timesteps_done = 0

while timesteps_done < TOTAL_TIMESTEPS:
    model.learn(total_timesteps=EVAL_INTERVAL, reset_num_timesteps=False)
    timesteps_done += EVAL_INTERVAL
    metrics = evaluate(model, env)
    metrics['timesteps'] = timesteps_done
    history.append(metrics)
    print(f"[{timesteps_done:6d} steps] success_rate={metrics['success_rate']:.0%}, "
          f"avg_steps={metrics['avg_steps']:.1f}, avg_reward={metrics['avg_reward']:.2f}")

save_path = os.path.expanduser('~/evo_robot_ws/online_adaptation_history.json')
with open(save_path, 'w') as f:
    json.dump(history, f, indent=2)
print(f'\nHistory saved to {save_path}')

env.close()
