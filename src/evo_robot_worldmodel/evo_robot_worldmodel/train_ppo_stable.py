from gym_env import EvoRobotEnv
from stable_baselines3 import PPO
import os

env = EvoRobotEnv(goal=(3.0, 0.0))

model = PPO(
    'MlpPolicy', env, verbose=1,
    n_steps=1024,
    batch_size=64,
    learning_rate=0.0001,
    ent_coef=0.01,
    gamma=0.99,
    device='cpu'
)
model.learn(total_timesteps=40000)

save_path = os.path.expanduser('~/evo_robot_ws/ppo_evo_robot_stable.zip')
model.save(save_path)
print(f'Model saved to {save_path}')

env.close()
