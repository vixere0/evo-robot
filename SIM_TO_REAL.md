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
- - LiDAR entegrasyonu simülasyonda çözülemedi: Gazebo Fortress'in gpu_lidar sensörü
  ogre2 (Ogre-Next) render engine'i gerektiriyor, ancak bu WSL2 + D3D12 render
  katmanında GenerateHwMipmaps çağrısında Ogre::UnimplementedException fırlatarak
  çöküyor (headless modda dahi). Klasik ogre engine'e geçildiğinde ise LiDAR sessizce
  render yapmadan sabit minimum menzil değerini (fallback) döndürüyor - bu, min/max
  menzil değerleri değiştirilerek deneysel olarak doğrulandı. Bu, native Linux veya
  Isaac Sim gibi farklı bir ortamda muhtemelen sorunsuz çalışacak, WSL2'ye özgü bir
  platform kısıtlamasıdır. Gerçek donanımda (RPLidar vb.) bu sorun oluşmayacaktır
  çünkü gerçek LiDAR driver'ları render engine'e bağımlı değildir.
