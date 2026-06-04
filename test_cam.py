import cv2

print("Buscando cámaras disponibles...")
for i in range(5):
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        print(f"  Camara encontrada en indice {i}")
        cap.release()
    else:
        print(f"  Indice {i} no disponible")