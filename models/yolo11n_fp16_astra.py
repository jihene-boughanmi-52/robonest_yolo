import onnxruntime as ort
import cv2
import numpy as np
import threading
import time

# -----------------------------
# Configuration
# -----------------------------
MODEL_PATH = "yolo11n_simplified_fp16.onnx"
VIDEO_OUTPUT = "output.avi"
FRAME_WIDTH = 640
FRAME_HEIGHT = 640
FRAME_SKIP = 1  # 1 = toutes les frames, augmenter pour réduire charge

# -----------------------------
# Charger modèle ONNX FP16 GPU
# -----------------------------
sess = ort.InferenceSession(MODEL_PATH, providers=["CUDAExecutionProvider"])
input_name = sess.get_inputs()[0].name

# -----------------------------
# Async capture Astra
# -----------------------------
class VideoStream:
    def __init__(self, src=0):
        self.cap = cv2.VideoCapture(src)
        self.ret, self.frame = self.cap.read()
        self.lock = threading.Lock()
        threading.Thread(target=self.update, daemon=True).start()

    def update(self):
        while True:
            ret, frame = self.cap.read()
            with self.lock:
                self.ret, self.frame = ret, frame

    def read(self):
        with self.lock:
            return self.ret, self.frame

stream = VideoStream(0)

# -----------------------------
# Video writer
# -----------------------------
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter(VIDEO_OUTPUT, fourcc, 20.0, (FRAME_WIDTH, FRAME_HEIGHT))

# -----------------------------
# Préprocess
# -----------------------------
def preprocess(frame):
    img = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
    img = img[:, :, ::-1].transpose(2,0,1).astype(np.float32)/255.0
    img = np.expand_dims(img, axis=0)
    return img

# -----------------------------
# Inference loop
# -----------------------------
frame_count = 0
start_time = time.time()

while True:
    ret, frame = stream.read()
    if not ret:
        break

    frame_count += 1
    if frame_count % FRAME_SKIP != 0:
        continue

    input_tensor = preprocess(frame)
    outputs = sess.run(None, {input_name: input_tensor})

    # Affichage FPS
    if frame_count % 10 == 0:
        elapsed = time.time() - start_time
        fps = frame_count / elapsed
        print(f"FPS: {fps:.2f}")

    # Écriture vidéo
    out.write(frame)

# Cleanup
out.release()
cv2.destroyAllWindows()
