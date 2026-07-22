import cv2

# İndirdiğimiz yüz tanıma modelini yüklüyoruz
yuz_bulucu = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
cap = cv2.VideoCapture(0)

print("Yüz algıalnıyor. kapatmak için q 'ya basın.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Kameradan görüntü alınamadı!")
        break
    
    genislik = 640
    yukseklik = 480
    boyutlandirilmis_frame = cv2.resize(frame, (genislik, yukseklik))
    gri = cv2.cvtColor(boyutlandirilmis_frame, cv2.COLOR_BGR2GRAY)
    
    # Gri resim üzerinde yüzleri arıyoruz 
    yuzler = yuz_bulucu.detectMultiScale(gri,
    scaleFactor=1.1, 
    minNeighbors=5)
    
    # çerçeve yapma kısmı
    for (x, y, w, h) in yuzler:
        cv2.rectangle(boyutlandirilmis_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(boyutlandirilmis_frame, "insan yüzü ", (x, y - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)


    cv2.imshow('HP Victus - Canli Yuz Algilama', boyutlandirilmis_frame)
    
    # 'q' tuşuna basılırsa döngüden çık
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
for i in range(5):
    cv2.waitKey(1)



