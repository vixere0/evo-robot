import json
import os
from counterfactual import CounterfactualReasoner

LOG_PATH = os.path.expanduser('~/evo_robot_ws/experience_log.jsonl')

entries = []
with open(LOG_PATH, 'r') as f:
    for line in f:
        entries.append(json.loads(line))

reasoner = CounterfactualReasoner()
goal = (3.0, 0.0)

# Birkaç ornek uzerinde counterfactual analiz yap
import random
random.seed(1)
samples = random.sample(range(len(entries)), 5)

for i in samples:
    e = entries[i]
    s = e['state']
    a = e['action']
    state_vec = [s['x'], s['y'], s['yaw_z'], s['yaw_w'], s['lin_vel'], s['ang_vel']]
    action_vec = [a['linear_x'], a['angular_z']]

    result = reasoner.compare_actions(state_vec, action_vec, goal)
    print(f"--- Sample {i} at ({s['x']:.2f}, {s['y']:.2f}) ---")
    print(f"  Actual action: {result['actual_action']}, dist_to_goal_after: {result['actual_dist_to_goal']:.3f}")
    print(f"  Best alternative: {result['best_action']}, dist_to_goal_after: {result['best_dist_to_goal']:.3f}")
    print(f"  Actual was best: {result['actual_was_best']} (rank {result['actual_rank']}/8), regret: {result['regret']:.3f}")
    print()
