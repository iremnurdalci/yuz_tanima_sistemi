import cv2
import numpy as np
import time
pb_path= "opencv_face_detector_uint8.pb"
pbtx_path="opencv_face_detector.pbtxt"
print(" bilgi! cnn modeli yükleniyor")
net= cv2.dnn.readNetFromTensorflow(pb_path,pbtx_path)
print("bilgi! model başariyla yüklendi")

cap= cv2.VideoCapture(0)
prev_time= 0

# VİDEO KAYDI AYARLARI
frame_width= int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))# kameranın çzöünürlüğünü aldığımız kısım
frame_height= int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*'mp4v')# video formatını mp4 olarak aldığımız kısım
out = cv2.VideoWriter('operasyon_kaydi.mp4',fourcc,30.0, (frame_width,frame_height))# dosya adı, format,fps, boyut

#KALMAN FİLRESİ AYARLARI
kalman= cv2.KalmanFilter(4,2)# 4= dinamik parametre sayısı.2= ölçüm parametresi
kalman.measurementMatrix= np.array([[1,0,0,0],[0,1,0,0]],np.float32)# kameranın gördüğü değerleri sisteme aktarma kısmı (konum olanlar 1)
kalman.transitionMatrix = np.array([[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]],np.float32)# geçiş matrisi= hedef bir sonraki adımda nerde olacak
kalman.processNoiseCov= np.array([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],np.float32)*0.01# sistemin yanılma payı 


while True:
  ret, frame= cap.read()
  if not ret:
   print(" hata kameradan görüntü alınamıyor")
   break
      # kalman filtresi tahmin kısmı
  tahmin = kalman.predict()
  tahmin_x = int(tahmin[0][0]) # hedefin tahmini x kordinatı
  tahmin_y = int(tahmin[1][0]) # hedefin tahmini y kordinatı

  hedef_kilitlendi = False # kameradan her yeni kare geldiğinde hedef yok diye varsayıyoruz

  
  (height,width)= frame.shape[:2]# kameradan görüntünün boyutlarını alır
  blob = cv2.dnn.blobFromImage(frame,1.0,(300,300),(104.0, 177.0, 123.0), swapRB=False, crop=False)# resmi parçaladık
  net.setInput(blob)# modele parçaladığımız kısmı veriyoruz
  detections = net.forward() # resmi inceler ve yüzleri tespit eder
  for i in range(0,detections.shape[2]):# modelin bulduğu yüzlere teker teker bakıyoruz
    confidence= detections[0,0,i,2]# ilk sıfır = frame kısmı, diğer  0 sabit tutulur,i = kaç tane yüz olduğunu söyler,2= yüz olduğundan % kaç emin olduğu kısım

    if confidence> 0.5:# eminlik skoru ½ 50 ise bu yüzdür
      box = detections[0,0,i,3:7]*np.array([width,height,width,height])#3-7 indisler arası yüzün kordinatları tutulur
      (startX,startY,endX,endY)=box.astype("int")

      hedef_kilitlendi= True # yüz bulduğuna emin olduğunda hedef kilitlenecek

      cv2.rectangle(frame,(startX,startY),(endX,endY),(0,255,0),2)# kare çizdirme
    
      text = f"yuz:%{confidence*100:.2f}"# f"{} paranteizn içine yazılan matematiksel hesabı yap ve yazdır demek
      cv2.putText(frame,text,(startX,startY-10),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,255,0),2)

      # KORDİNAT HESAPLAMASI KISMI
      centerX= (startX + endX)//2 # dikdörtgenin ortasına kilitlenme noktası koyduk
      centerY= (startY + endY)//2

      olcum = np.array([[np.float32(centerX)],[np.float32(centerY)]])
      kalman.correct(olcum)# yüz bulununca  gerçek konumunu kalmana verip günceller

      cv2.circle( frame,(centerX,centerY),4,(0,0,255),-1)
      print(f" \r HEDEF KİLİTLENDİ! X: {centerX} Y: { centerY}"  ,end="",flush=True)# \r ve end komutu ile aşağı satıra geçmeyi durdurduk flush=true kısmı da veriyi hafızada bekletmeden termianel yazar

  cv2.circle( frame, (tahmin_x,tahmin_y),5,(0,0,200),-1)# yüz kaybolduktan sonra nereye gittiğini tahmin eden nokta
  # FPS HESAPLAMA KISMI
  current_time= time.time()# karenin işlenmesi bittiğindeki saniyeyi alır
  fps= 1/ ( current_time- prev_time)# fps hesaplama ( saniyede kaç kare işliyor)
  prev_time= current_time
  cv2.putText( frame, f"FPS: {int(fps)}",(10,30),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,0,0),2) # 10,30 piksellerine bunu yazdırdık


  if hedef_kilitlendi:
    out.write(frame)
 
  cv2.imshow(" cnn yuz tespiti",frame)
  if cv2.waitKey(1) & 0xFF ==ord('q'):
    break

cap.release()
out.release()# kaydı kapatma kısmı
cv2.destroyAllWindows()
for i in range(5):
    cv2.waitKey(1) 


