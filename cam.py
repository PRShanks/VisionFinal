import cv2

for i in range(5):
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        ret, frame = cap.read()
        print(f"Cámara {i}: {'OK' if ret else 'Sin frame'}")
        cap.release()