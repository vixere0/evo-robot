from gym_env import EvoRobotEnv
from stable_baselines3 import PPO
import os

env = EvoRobotEnv(goal=(3.0, 0.0))

model = PPO('MlpPolicy', env, verbose=1, n_steps=256, batch_size=64, device='cpu')
model.learn(total_timesteps=20000)

save_path = os.path.expanduser('~/evo_robot_ws/ppo_evo_robot.zip')
model.save(save_path)
print(f'Model saved to {save_path}')

env.close()
