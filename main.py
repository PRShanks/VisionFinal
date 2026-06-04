# ============================================================
# DETECTOR DE SOMNOLENCIA EN TIEMPO REAL
# Proyecto Final — Visión Computacional
# Universidad Autónoma de Occidente
# Integrantes: Nicolás Pulido, Carlos Pérez, Julio César, David Alvarado
# ============================================================

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import time
import winsound

# ============================================================
# CONFIGURACIÓN
# ============================================================
RUTA_MODELO   = "modelo_somnolencia_mobilenet.h5"
IMG_SIZE      = (224, 224)
UMBRAL_PROB   = 0.83
FRAMES_ALERTA = 28
CLASES        = ["nosomnoliento", "somnoliento"]

COLOR_OK      = (0, 200, 0)
COLOR_DANGER  = (0, 0, 255)
COLOR_TEXT    = (255, 255, 255)

# ============================================================
# CARGAR MODELO
# ============================================================
print("Cargando modelo...")
modelo = load_model(RUTA_MODELO)
print("Modelo cargado correctamente")

# ============================================================
# DETECTOR DE ROSTROS — OpenCV Haar Cascade
# ============================================================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ============================================================
# FUNCIONES
# ============================================================
def preprocesar(roi_bgr):
    img = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, IMG_SIZE)
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def beep_alerta():
    try:
        winsound.Beep(1000, 500)
    except Exception:
        pass

def dibujar_hud(frame, estado, prob, frames_consecutivos, fps):
    h, w = frame.shape[:2]

    # Barra superior
    color_barra = COLOR_DANGER if estado == "SOMNOLIENTO" else COLOR_OK
    cv2.rectangle(frame, (0, 0), (w, 60), color_barra, -1)

    texto = "SOMNOLIENTO" if estado == "SOMNOLIENTO" else "DESPIERTO"
    cv2.putText(frame, texto, (15, 42),
                cv2.FONT_HERSHEY_DUPLEX, 1.4, COLOR_TEXT, 2)
    cv2.putText(frame, f"Prob: {prob:.2%}", (w - 210, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLOR_TEXT, 2)

    # Barra inferior
    cv2.rectangle(frame, (0, h - 40), (w, h), (30, 30, 30), -1)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_TEXT, 1)
    cv2.putText(frame, f"Alertas: {frames_consecutivos}/{FRAMES_ALERTA}",
                (160, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_TEXT, 1)
    cv2.putText(frame, "Q: salir", (w - 120, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_TEXT, 1)

    # Overlay de peligro
    if frames_consecutivos >= FRAMES_ALERTA:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 200), -1)
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        cv2.putText(frame, "PELIGRO!", (w//2 - 150, h//2),
                    cv2.FONT_HERSHEY_DUPLEX, 2.5, COLOR_TEXT, 4)
        cv2.putText(frame, "CONDUCTOR DORMIDO", (w//2 - 210, h//2 + 65),
                    cv2.FONT_HERSHEY_DUPLEX, 1.2, COLOR_TEXT, 2)

    return frame

# ============================================================
# LOOP PRINCIPAL
# ============================================================
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: No se pudo abrir la camara")
        return

    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    frames_somnoliento = 0
    ultima_alerta      = 0
    COOLDOWN_ALERTA    = 5
    t_prev             = time.time()

    print("Detector iniciado. Presiona Q para salir.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # FPS
        t_now  = time.time()
        fps    = 1.0 / (t_now - t_prev + 1e-6)
        t_prev = t_now

        estado = "SIN ROSTRO"
        prob   = 0.0

        # Detectar rostros
        gris   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rostros = face_cascade.detectMultiScale(
            gris, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
        )

        if len(rostros) > 0:
            # Tomar el rostro más grande
            x, y, w_r, h_r = max(rostros, key=lambda r: r[2] * r[3])

            # Recortar solo la zona de los ojos (mitad superior del rostro)
            ojo_y2 = y + h_r // 2
            roi = frame[y:ojo_y2, x:x+w_r]

            if roi.size > 0:
                img_input  = preprocesar(roi)
                prediccion = modelo.predict(img_input, verbose=0)
                print(f"Prob somnoliento: {float(prediccion[0][0]):.3f}")
                

                # Detectar si es salida softmax (2) o sigmoide (1)
                if prediccion.shape[-1] == 2:
                    prob_somnoliento = float(prediccion[0][0])
                else:
                    prob_somnoliento = float(prediccion[0][0])

                prob = prob_somnoliento

                if prob >= UMBRAL_PROB:
                    estado = "SOMNOLIENTO"
                    frames_somnoliento += 1
                    if (frames_somnoliento >= FRAMES_ALERTA and
                            time.time() - ultima_alerta > COOLDOWN_ALERTA):
                        beep_alerta()
                        ultima_alerta = time.time()
                else:
                    estado = "DESPIERTO"
                    frames_somnoliento = max(0, frames_somnoliento - 1)

            # Dibujar recuadro rostro
            color_bb = COLOR_DANGER if estado == "SOMNOLIENTO" else COLOR_OK
            cv2.rectangle(frame, (x, y), (x+w_r, y+h_r), color_bb, 2)

        else:
            frames_somnoliento = max(0, frames_somnoliento - 1)

        frame = dibujar_hud(frame, estado, prob, frames_somnoliento, fps)
        cv2.imshow("Detector de Somnolencia — UAO", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Detector cerrado.")

if __name__ == "__main__":
    main()