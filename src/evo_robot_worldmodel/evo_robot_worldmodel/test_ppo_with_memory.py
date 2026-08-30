import sys
import os
sys.path.insert(0, os.path.expanduser('~/evo_robot_ws/src/evo_robot_memory/evo_robot_memory'))

from gym_env import EvoRobotEnv
from stable_baselines3 import PPO
from episodic_memory import EpisodicMemory
import numpy as np

model_path = os.path.expanduser('~/evo_robot_ws/ppo_evo_robot.zip')
model = PPO.load(model_path)

env = EvoRobotEnv(goal=(3.0, 0.0))
memory = EpisodicMemory()

n_episodes = 5

for ep in range(n_episodes):
    obs, _ = env.reset()
    start_pos = (float(obs[0]), float(obs[1]))
    total_reward = 0
    action_history = []

    for step in range(200):
        action, _ = model.predict(obs, deterministic=True)
        action_history.append(list(action))
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break

    end_pos = (float(obs[0]), float(obs[1]))
    success = bool(terminated)

    lesson = memory.record_episode(
        start_pos=start_pos, end_pos=end_pos, goal=(3.0, 0.0),
        steps=step + 1, total_reward=total_reward,
        success=success, action_history=action_history
    )
    print(f'Episode {ep+1}: success={success}, steps={step+1}, reward={total_reward:.2f}')
    print(f'  Lesson: {lesson}')

print()
print(memory.summarize())
env.close()
