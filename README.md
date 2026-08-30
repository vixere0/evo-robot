# EVO-ROBOT

Kendi yeteneklerini ve gecmis deneyimlerini modelleyen, world-model tabanli
counterfactual reasoning ile cevrimici ogrenen bir embodied agent.

## Arastirma Sorusu

Bir embodied agent, kendi yeteneklerini ve gecmis basarisizliklarini modelleyerek
world-model tabanli counterfactual reasoning ile cevrimici olarak daha guvenli ve
verimli bir policy ogrenebilir mi?

## Mimari

sensor (kamera+LiDAR) -> perception (YOLO) -> state
                                                  |
                            world model <- state + action
                                  |
                      self-model + episodic memory
                                  |
                            PPO policy -> action
                                  |
                       counterfactual reasoning

## Paketler

- evo_robot_description: Robot URDF modeli, Gazebo launch dosyalari
- evo_robot_perception: YOLO tabanli nesne tespiti, yapilandirilmis state yayini
- evo_robot_worldmodel: Dynamics model, PPO policy, counterfactual reasoning, ablation study
- evo_robot_memory: Episodic memory, kural-tabanli lesson cikarimi

## Sonuclar (ozet)

- Dynamics model: cm-hassasiyetinde state tahmini (test loss: 0.0004)
- PPO policy: hedefe ulasma goreminde %60-100 arasi success rate (egitim stabilitesine bagli)
- Ablation study: baseline PPO vs PPO+world-model-augmented observation karsilastirmasi
- Online adaptation: 30000 timestep boyunca dalgali ama gozlemlenebilir ogrenme egrisi

## Bilinen Kisitlar

- LiDAR (gpu_lidar) WSL2 render ortaminda sorunlu, kamera+YOLO ile ilerlendi
- PPO egitim stabilitesi dusuk (bkz. online_adaptation_history.json) - bu bulgu,
  self-model/memory katmanlarinin neden gerekli oldugunu ampirik olarak destekliyor
- Sim-to-real henuz yapilmadi (bkz. SIM_TO_REAL.md)

## Kurulum

Ubuntu 22.04 + ROS2 Humble + Gazebo Fortress gerektirir.

    cd evo_robot_ws
    colcon build
    source install/setup.bash
    ros2 launch evo_robot_description sim.launch.py
