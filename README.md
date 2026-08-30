# EVO-ROBOT

An embodied agent that models its own capabilities and past experiences,
learning online through world-model-based counterfactual reasoning.

## Research Question

Can an embodied agent learn a safer and more efficient policy online by
modeling its own capabilities and past failures through world-model-based
counterfactual reasoning?

## Architecture

sensors (camera+LiDAR) -> perception (YOLO) -> state
                                                  |
                            world model <- state + action
                                  |
                      self-model + episodic memory
                                  |
                            PPO policy -> action
                                  |
                       counterfactual reasoning

## Packages

- evo_robot_description: Robot URDF model, Gazebo launch files
- evo_robot_perception: YOLO-based object detection, structured state publishing
- evo_robot_worldmodel: Dynamics model, PPO policy, counterfactual reasoning, ablation study
- evo_robot_memory: Episodic memory, rule-based lesson extraction

## Results (summary)

- Dynamics model: centimeter-level accuracy in state prediction (test loss: 0.0004)
- PPO policy: 60-100% success rate on a goal-reaching task (varies with training stability)
- Ablation study: baseline PPO vs PPO with world-model-augmented observation
- Online adaptation: a noisy but observable learning curve over 30000 timesteps

## Known Limitations

- LiDAR (gpu_lidar) is unreliable in the WSL2 rendering environment; camera+YOLO
  was used instead
- PPO training stability is low (see online_adaptation_history.json); this finding
  empirically supports the need for the self-model/memory layers
- Sim-to-real transfer has not been done yet (see SIM_TO_REAL.md)

## Setup

Requires Ubuntu 22.04 + ROS2 Humble + Gazebo Fortress.

    cd evo_robot_ws
    colcon build
    source install/setup.bash
    ros2 launch evo_robot_description sim.launch.py
