from gym_env import EvoRobotEnv
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
import os

env = EvoRobotEnv(goal=(3.0, 0.0))
eval_env = EvoRobotEnv(goal=(3.0, 0.0))

model = PPO('MlpPolicy', env, verbose=1, n_steps=256, batch_size=64,
            learning_rate=0.0003, device='cpu')

eval_callback = EvalCallback(
    eval_env,
    best_model_save_path=os.path.expanduser('~/evo_robot_ws/best_model/'),
    log_path=os.path.expanduser('~/evo_robot_ws/eval_logs/'),
    eval_freq=2000,
    n_eval_episodes=5,
    deterministic=True,
)

model.learn(total_timesteps=35000, callback=eval_callback)
print('Training done. Best model saved in ~/evo_robot_ws/best_model/')
env.close()
eval_env.close()
