import tensorrt as trt

onnx_file_path = "/home/robonest/ros2_yolov8_ws/yolov8n.onnx"   # chemin vers ton modèle ONNX
engine_file_path = "/home/robonest/ros2_yolov8_ws/yolov8n.engine"  # chemin où sera créé le engine

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

builder = trt.Builder(TRT_LOGGER)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, TRT_LOGGER)

# Lire le fichier ONNX
with open(onnx_file_path, "rb") as f:
    if not parser.parse(f.read()):
        print("Erreur lors du parsing ONNX")
        for i in range(parser.num_errors):
            print(parser.get_error(i))

# Configuration du builder
builder.max_batch_size = 1
builder.max_workspace_size = 1 << 30  # 1 Go
builder.fp16_mode = True  # FP16 pour Jetson

# Construire le engine
engine = builder.build_cuda_engine(network)

# Sauvegarder le engine
with open(engine_file_path, "wb") as f:
    f.write(engine.serialize())

print("✅ TensorRT engine créé :", engine_file_path)
