from gym_env import EvoRobotEnv
from stable_baselines3 import PPO
import json
import os

MODEL_PATH = os.path.expanduser('~/evo_robot_ws/best_model/best_model.zip')
LOG_PATH = os.path.expanduser('~/evo_robot_ws/experience_log_diverse.jsonl')

model = PPO.load(MODEL_PATH)
env = EvoRobotEnv(goal=(3.0, 0.0))

log_file = open(LOG_PATH, 'w')
n_episodes = 30
total_steps = 0

for ep in range(n_episodes):
    obs, _ = env.reset()
    for step in range(200):
        # deterministic=False -> stokastik, cesitli action degerleri uretir
        action, _ = model.predict(obs, deterministic=False)
        entry = {
            'state': {
                'x': float(obs[0]), 'y': float(obs[1]),
                'yaw_z': float(obs[2]), 'yaw_w': float(obs[3]),
                'lin_vel': float(obs[4]), 'ang_vel': float(obs[5]),
            },
            'action': {
                'linear_x': float(action[0]) * 0.5,
                'angular_z': float(action[1]) * 1.0,
            }
        }
        obs, reward, terminated, truncated, _ = env.step(action)
        entry['next_state'] = {
            'x': float(obs[0]), 'y': float(obs[1]), 'yaw_z': float(obs[2])
        }
        log_file.write(json.dumps(entry) + '\n')
        total_steps += 1
        if terminated or truncated:
            break
    if (ep + 1) % 5 == 0:
        print(f'Episode {ep+1}/{n_episodes} done, total_steps={total_steps}')

log_file.close()
print(f'\nSaved {total_steps} diverse steps to {LOG_PATH}')
env.close()
