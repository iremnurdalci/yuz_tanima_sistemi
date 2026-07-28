<h1 align="center"> Otonom Yüz Takip ve Akıllı Kayıt Sistemi</h1>

<p align="center">
  <b>Gerçek Zamanlı Bilgisayarlı Görü, Derin Öğrenme ve Kalman Filtresi Tabanlı Otonom Takip Mimarisi</b>
</p>

##  Proje Hakkında
Bu proje, kamera üzerinden alınan gerçek zamanlı görüntüleri analiz ederek dinamik hedef tespiti ve kesintisiz takibi yapan otonom bir sistemdir. Sistem, hedefin kadrajda olduğu anları tespit ederek **otonom video kaydı** başlatır. Hedefin anlık olarak sensörden (kameradan) kaybolduğu durumlarda ise **Kalman Filtresi** devreye girerek hedefin yörüngesini ve hızını hesaplar, takibi kesintisiz sürdürür.

Savunma sanayisi standartlarındaki otonom kilitlenme ve iz sürme mantığı referans alınarak geliştirilmiştir.

## 🧠 Kullanılan Mimariler ve Teknolojiler

*   **Algılayıcı Göz (Derin Öğrenme):** Hedef tespiti için OpenCV'nin DNN (Deep Neural Network) modülü ve TensorFlow tabanlı **SSD (Single Shot MultiBox Detector)** CNN mimarisi kullanılmıştır. Haar Cascade gibi geleneksel yöntemlere kıyasla çok daha yüksek isabet oranı sağlar.
*   **Tahmin Edici Beyin (Sinyal İşleme):** Hedefin hızını ($V_x$, $V_y$) ve yörüngesini hesaplamak, kayıp anlarında konum tahmini yapmak için **Kalman Filtresi** entegre edilmiştir.
*   **Optimizasyon:** Sistem kaynaklarını (bellek ve işlemci) korumak adına sürekli kayıt yerine, "Flag-based" (Bayrak tabanlı) şartlı kayıt mekanizması geliştirilmiştir.

## ⚙️ Temel Özellikler
- [x] **Gerçek Zamanlı Kilitlenme:** Güven skoru (Confidence) > 0.5 olan hedeflere anında kilitlenme.
- [x] **Akıllı Kayıt:** Sadece hedef kadrajdayken diske video yazma işlemi (Büyük veri tasarrufu).
- [x] **Donanım İvmelenmesi:** Yüksek FPS ile kesintisiz analiz performansı.

## 🛠️ Temel Fonksiyonlar ve İşlevleri
Projeyi geliştirirken OpenCV'nin şu temel metotları üzerine bir mimari inşa edilmiştir:
*   `cv2.dnn.blobFromImage()`: Görüntüyü CNN modelinin anlayabileceği tensör (blob) formatına çevirir ve normalize eder.
*   `cv2.KalmanFilter(4, 2)`: 4 dinamik değişken (X, Y, Hız_X, Hız_Y) ve 2 ölçüm değeri (X, Y) ile yörünge tahmin sistemini başlatır.
*   `kalman.predict()`: Hedefin bir sonraki karede nerede olacağını matematiksel olarak öngörür.
*   `kalman.correct(olcum)`: Modelin bulduğu gerçek koordinatları sisteme vererek Kalman'ın hata payını sıfırlar ve ivmeyi günceller.
*   `cv2.VideoWriter()`: İşlenen kareleri otonom olarak .mp4 formatında mühürler.

## 🎓 Proje Çıktıları ve Öğrenilenler
Bu geliştirme süreci boyunca;
1. Önceden eğitilmiş ağır sinir ağı modellerinin canlı yayına nasıl entegre edileceği,
2. Sensör verilerinin (ölçüm) kesildiği kriz anlarında sistemin nasıl ayakta tutulacağı (Hata toleransı),
3. Matris cebiri kullanılarak yazılıma temel fizik kurallarının (Konum = Hız x Zaman) nasıl öğretileceği deneyimlenmiştir.

---
