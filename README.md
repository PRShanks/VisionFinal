#  Detector de Somnolencia en Conductores de Carga Pesada

> Sistema de visión computacional en tiempo real para la detección de somnolencia en conductores, desarrollado como proyecto final de la materia **Visión Computacional con Deep Learning** — Universidad Autónoma de Occidente.

**Integrantes:** Nicolás Pulido · Carlos Pérez · Julio César · David Alvarado  
**Profesor:** Nicolás Llanos Neuta  
**Accuracy del modelo:** `99.39%` sobre 8,358 imágenes de prueba

---

##  Tabla de contenidos

- [¿Qué hace este sistema?](#-qué-hace-este-sistema)
- [Pipeline](#-pipeline)
- [Resultados](#-resultados)
- [Requisitos](#-requisitos)
- [Instalación y ejecución](#-instalación-y-ejecución)
- [Estructura del proyecto](#-estructura-del-proyecto)
- [Dataset](#-dataset)
- [Modelo](#-modelo)
- [Tecnologías](#-tecnologías)

---

##  ¿Qué hace este sistema?

El sistema captura video desde la webcam, detecta el rostro del conductor en cada frame y clasifica su estado usando un modelo MobileNetV2 entrenado con Transfer Learning. Si detecta somnolencia durante 15 frames consecutivos, activa una alerta visual (pantalla roja) y una alerta sonora (beep).

**Clases que detecta:**
| Clase | Descripción |
|---|---|
| `nosomnoliento` | Conductor despierto y alerta |
| `somnoliento` | Conductor con signos de somnolencia (ojos cerrados, microsueño) |

---

## 🔄 Pipeline

```
Webcam
  ↓
Detección de rostro (OpenCV Haar Cascade)
  ↓
Recorte de ROI (región del rostro)
  ↓
Preprocesamiento (resize 224×224, normalización)
  ↓
Inferencia con MobileNetV2
  ↓
Probabilidad de somnolencia
  ↓
Sistema de alerta:
  - Prob < 60% → Barra verde "DESPIERTO"
  - Prob ≥ 60% → Contador de frames sube
  - 15+ frames consecutivos → Pantalla roja "¡PELIGRO!" + Beep sonoro
```

---

##  Resultados

| Métrica | Valor |
|---|---|
| Accuracy en test | **99.39%** |
| Precisión nosomnoliento | 1.00 |
| Recall nosomnoliento | 0.99 |
| Precisión somnoliento | 0.99 |
| Recall somnoliento | 1.00 |
| F1-score macro | 0.99 |
| Imágenes de prueba | 8,358 |
| FPS en CPU | ~17 |

El modelo fue entrenado con **MobileNetV2** preentrenado en ImageNet (Transfer Learning) sobre **41,793 imágenes** de conductores en dos estados: somnoliento y no somnoliento.

---

## 🛠 Requisitos

### Sistema operativo
- Windows 10/11 (el sistema de alertas usa `winsound`, exclusivo de Windows)
- Para Linux/Mac: reemplaza `winsound.Beep()` por `pygame.mixer` o simplemente coméntalo

### Software requerido

| Herramienta | Versión mínima | Link |
|---|---|---|
| Python | 3.10+ | [python.org](https://python.org) |
| uv | cualquier | [docs.astral.sh/uv](https://docs.astral.sh/uv) |
| Git | cualquier | [git-scm.com](https://git-scm.com) |

### Cámara
- Webcam integrada o USB (mínimo 720p recomendado)

---

##  Instalación y ejecución

### Paso 1 — Clonar el repositorio

```bash
git clone https://github.com/tu-usuario/VisionFinal.git
cd VisionFinal
```

### Paso 2 — Crear entorno virtual con uv

```bash
# Instalar uv si no lo tienes
pip install uv

# Crear el entorno virtual
uv venv

# Activar el entorno (Windows PowerShell)
.venv\Scripts\activate

# Activar el entorno (Windows CMD)
.venv\Scripts\activate.bat

# Activar el entorno (Linux/Mac)
source .venv/bin/activate
```

### Paso 3 — Instalar dependencias

```bash
uv pip install tensorflow opencv-python numpy
```

> **Nota:** TensorFlow pesa ~500MB. La primera instalación puede tardar varios minutos según tu conexión.

### Paso 4 — Verificar que el modelo esté en la carpeta raíz

Asegúrate de que el archivo `modelo_somnolencia_mobilenet.h5` esté en la raíz del proyecto (al mismo nivel que `main.py`). Si no lo tienes, descárgalo desde el Drive del equipo o entrénalo siguiendo el notebook de Colab.

### Paso 5 — Ejecutar el detector

```bash
uv run main.py
```

Se abrirá una ventana con la cámara en vivo. Presiona **Q** para salir o **ESC** para cerrar.

---

## 🗂 Estructura del proyecto

```
VisionFinal/
│
├── main.py                          # Script principal del detector en tiempo real
├── modelo_somnolencia_mobilenet.h5  # Modelo entrenado (MobileNetV2)
├── pyproject.toml                   # Configuración del proyecto
├── .venv/                           # Entorno virtual (no se sube a git)
└── README.md                        # Este archivo
```

---

## ⚡ Ejecución rápida

Si ya tienes Python 3.10+ y las dependencias instaladas, simplemente:

```bash
.venv\Scripts\activate          # Activar entorno
uv run main.py                  # Ejecutar detector
```

Para salir: presiona **Q** o **ESC** en la ventana del detector.

---

##  Dataset

El modelo fue entrenado con el dataset **datavision**, construido a partir de imágenes de conductores en estado somnoliento y no somnoliento, recolectadas de fuentes públicas y organizadas manualmente.

| Clase | Imágenes | Porcentaje |
|---|---|---|
| nosomnoliento | 19,445 | 46.5% |
| somnoliento | 22,348 | 53.5% |
| **Total** | **41,793** | **100%** |

**Split utilizado:**
- Train: 80% (33,435 imágenes)
- Validación: 20% (8,358 imágenes)

**Preprocesamiento:**
- Resize a 224×224 px
- Rescaling integrado en el modelo: [0,255] → [-1,1]
- Data Augmentation solo en train: `RandomFlip` horizontal + `RandomRotation` ±10°

---

##  Modelo

**Arquitectura:** MobileNetV2 con Transfer Learning

```
Input (224×224×3)
  ↓
RandomFlip + RandomRotation    ← Data Augmentation
  ↓
Rescaling (÷127.5 − 1)        ← Normalización MobileNetV2
  ↓
MobileNetV2 base (congelada)   ← 2,257,984 parámetros preentrenados en ImageNet
  ↓
GlobalAveragePooling2D
  ↓
Dropout (0.3)                  ← Regularización
  ↓
Dense (2, softmax)             ← Clasificación binaria
```

**Configuración de entrenamiento:**
- Optimizer: `Adam` con `lr=0.001`
- Loss: `SparseCategoricalCrossentropy`
- Callbacks: `ModelCheckpoint` (guarda el mejor modelo) + `EarlyStopping` (patience=3)
- Épocas entrenadas: 10
- Val accuracy final: ~97.83%

---

##  Parámetros configurables

En `main.py` puedes ajustar estos parámetros al inicio del archivo:

```python
RUTA_MODELO   = "modelo_somnolencia_mobilenet.h5"  # Ruta del modelo
IMG_SIZE      = (224, 224)   # Tamaño de imagen (debe coincidir con el entrenamiento)
UMBRAL_PROB   = 0.6          # Probabilidad mínima para considerar somnoliento (0.0 - 1.0)
FRAMES_ALERTA = 15           # Frames consecutivos para disparar la alerta
COOLDOWN_ALERTA = 5          # Segundos mínimos entre alertas sonoras consecutivas
```

---

## 🛠 Tecnologías

| Tecnología | Uso |
|---|---|
| TensorFlow / Keras | Entrenamiento e inferencia del modelo |
| MobileNetV2 | Arquitectura base (Transfer Learning) |
| OpenCV | Detección facial con Haar Cascade + captura de webcam |
| uv | Gestión del entorno virtual y dependencias |
| winsound | Alertas sonoras (Windows) |
| Python 3.12 | Lenguaje principal |
| Google Colab | Entrenamiento del modelo (GPU T4) |

---

##  Solución de problemas comunes

**Error: No se pudo abrir la cámara**
```bash
# Verificar que la cámara no esté siendo usada por otra app
# Cambiar el índice de cámara en main.py:
cap = cv2.VideoCapture(1)  # Probar con 1 si 0 no funciona
```

**Error: No module named 'tensorflow'**
```bash
# Asegúrate de activar el entorno antes de ejecutar
.venv\Scripts\activate
uv run main.py
```

**El modelo no detecta somnolencia (siempre dice DESPIERTO)**
```bash
# Bajar el umbral de probabilidad en main.py:
UMBRAL_PROB = 0.4  # Más sensible
```

**Advertencia de TensorFlow sobre GPU en Windows**
```
WARNING:tensorflow:TensorFlow GPU support is not available on native Windows...
```
Esto es normal. TensorFlow no usa GPU en Windows nativo a partir de la versión 2.11. El sistema funciona correctamente con CPU (~17 FPS). Para usar GPU en Windows instala el plugin `tensorflow-directml` o usa WSL2.

---

## 📄 Licencia

Proyecto académico — Universidad Autónoma de Occidente, 2026.