import pyttsx3
import threading
import queue

def speech_worker(q: queue.Queue):
    engine = pyttsx3.init()
    engine.setProperty('rate', 150)
    while True:
        text = q.get()            # espera até ter algo na fila
        engine.say(text)
        engine.runAndWait()
        q.task_done()