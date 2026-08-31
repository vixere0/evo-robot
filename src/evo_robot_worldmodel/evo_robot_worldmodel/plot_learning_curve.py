import json
import matplotlib
matplotlib.use('Agg')  # GUI penceresi acmadan dosyaya kaydet
import matplotlib.pyplot as plt
import os

HISTORY_PATH = os.path.expanduser('~/evo_robot_ws/online_adaptation_history.json')
OUT_PATH = os.path.expanduser('~/evo_robot_ws/learning_curve.png')

with open(HISTORY_PATH, 'r') as f:
    history = json.load(f)

timesteps = [h['timesteps'] for h in history]
success_rates = [h['success_rate'] * 100 for h in history]
avg_rewards = [h['avg_reward'] for h in history]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

ax1.plot(timesteps, success_rates, marker='o', color='#2563eb', linewidth=2)
ax1.set_ylabel('Success Rate (%)')
ax1.set_title('EVO-ROBOT: Online Adaptation Learning Curve')
ax1.set_ylim(-5, 105)
ax1.grid(True, alpha=0.3)

ax2.plot(timesteps, avg_rewards, marker='o', color='#dc2626', linewidth=2)
ax2.set_xlabel('Training Timesteps')
ax2.set_ylabel('Average Episode Reward')
ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(OUT_PATH, dpi=150)
print(f'Saved plot to {OUT_PATH}')
