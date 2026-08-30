import json
import os
import numpy as np

class EpisodicMemory:
    def __init__(self, log_path='~/evo_robot_ws/episodic_memory.jsonl'):
        self.log_path = os.path.expanduser(log_path)
        self.episodes = []
        self._load_existing()

    def _load_existing(self):
        if os.path.exists(self.log_path):
            with open(self.log_path, 'r') as f:
                for line in f:
                    self.episodes.append(json.loads(line))

    def record_episode(self, start_pos, end_pos, goal, steps, total_reward,
                        success, action_history):
        """Bir episode'un deneyimini kaydet ve basit bir 'lesson' cikar."""
        action_history = np.array(action_history)
        mean_ang_vel = float(np.mean(np.abs(action_history[:, 1]))) if len(action_history) > 0 else 0.0
        mean_lin_vel = float(np.mean(action_history[:, 0])) if len(action_history) > 0 else 0.0

        lesson = self._derive_lesson(success, steps, mean_ang_vel, mean_lin_vel)

        entry = {
            'start_pos': list(start_pos),
            'end_pos': list(end_pos),
            'goal': list(goal),
            'steps': steps,
            'total_reward': total_reward,
            'success': success,
            'mean_ang_vel': mean_ang_vel,
            'mean_lin_vel': mean_lin_vel,
            'lesson': lesson,
        }
        self.episodes.append(entry)
        with open(self.log_path, 'a') as f:
            f.write(json.dumps(entry) + '\n')
        return lesson

    def _derive_lesson(self, success, steps, mean_ang_vel, mean_lin_vel):
        """Kural-tabanli basit 'ders cikarma'. Ileride LLM ile degistirilebilir."""
        if success and steps < 100:
            return f'Fast success: low steps ({steps}) with ang_vel~{mean_ang_vel:.2f}, this pattern works well.'
        elif success:
            return f'Success but slow ({steps} steps): consider higher mean_lin_vel (was {mean_lin_vel:.2f}).'
        else:
            if mean_ang_vel > 0.7:
                return f'Failed with high ang_vel ({mean_ang_vel:.2f}): excessive turning may prevent reaching goal.'
            elif mean_lin_vel < 0:
                return f'Failed with negative lin_vel ({mean_lin_vel:.2f}): robot moved backward on average, likely stuck or confused.'
            elif mean_lin_vel < 0.2:
                return f'Failed with low lin_vel ({mean_lin_vel:.2f}): too slow, ran out of steps.'
            else:
                return f'Failed (steps={steps}): pattern unclear, needs more exploration.'

    def summarize(self):
        """Tum biriken deneyimlerden ozet cikar."""
        if not self.episodes:
            return 'No episodes recorded yet.'
        successes = [e for e in self.episodes if e['success']]
        success_rate = len(successes) / len(self.episodes)
        avg_steps_success = np.mean([e['steps'] for e in successes]) if successes else 0
        return (f'Total episodes: {len(self.episodes)}, '
                f'success_rate: {success_rate:.2%}, '
                f'avg_steps_when_success: {avg_steps_success:.1f}')
