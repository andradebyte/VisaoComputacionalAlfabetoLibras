import cv2
import time
from ultralytics import YOLO
import threading
import queue
from speech import speech_worker

# Fila para armazenar textos a serem falados
speech_queue = queue.Queue()

# Inicia o thread de fala como daemon (termina junto com o programa)
threading.Thread(target=speech_worker, args=(speech_queue,), daemon=True).start()

# Carrega o modelo
model = YOLO('best.pt')

# Abre a câmera
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Não consegui abrir a câmera.")

last_spoken_time = 0.0
min_interval = 2.0  # segundos mínimos entre falas

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = list(model(frame, conf=0.25, stream=True))
    annotated = frame.copy()

    for r in results:
        annotated = r.plot()
        cls_idxs = r.boxes.cls.cpu().numpy().astype(int)

        for idx in cls_idxs:
            letter = model.names[idx]
            now = time.time()
            if now - last_spoken_time >= min_interval:
                print(f"Enfileirando fala: {letter}")
                speech_queue.put(letter)   # coloca na fila sem bloquear
                last_spoken_time = now

    cv2.imshow('Reconhecimento de Libras', annotated)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
