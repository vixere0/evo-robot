# Sim-to-Real Plan (Future Work)

Bu proje şu anda tamamen simülasyonda (Gazebo Fortress) geliştirilmiştir.
Gerçek donanıma geçiş için planlanan adımlar:

## Hedef Donanım
- Differential-drive mobil platform (2 tekerlekli + caster)
- Jetson Nano/Orin veya Raspberry Pi 4/5
- USB kamera (mevcut simülasyondaki 640x480 kamera ile eşleşen)
- 2D LiDAR (RPLidar A1 veya benzeri)
- IMU (opsiyonel, odometry doğruluğu için)

## Aktarım Stratejisi
1. URDF'i gerçek robotun fiziksel ölçüleriyle güncelle (kütle, atalet, tekerlek yarıçapı)
2. ROS2 node'ları (perception, world model, PPO policy) değişmeden gerçek donanımda çalıştırılabilir
   - Simülasyon-özel kısımlar (Gazebo plugin'leri) gerçek donanım driver'larıyla değiştirilir
3. Sim-to-real gap ölçümü: aynı PPO policy'sini gerçek robotta çalıştırıp
   simülasyondaki success rate ile karşılaştır
4. Domain randomization: simülasyonda sürtünme, gecikme, sensör gürültüsü
   parametrelerini rastgele değiştirerek policy'yi daha genellenebilir hale getir

## Bilinen Riskler
- Sim-to-real gap: PPO policy'si gerçek dünyada büyük olasılıkla performans kaybı yaşar
- LiDAR entegrasyonu simülasyonda tam çözülemedi (gpu_lidar render sorunu),
  gerçek donanımda bu sorun olmayacak çünkü gerçek LiDAR driver kullanılacak
