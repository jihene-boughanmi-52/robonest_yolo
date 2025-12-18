import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import os

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def build_engine(onnx_file_path, engine_file_path, fp16_mode=True):
    with trt.Builder(TRT_LOGGER) as builder, \
         builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)) as network, \
         trt.OnnxParser(network, TRT_LOGGER) as parser:

        builder.max_workspace_size = 1 << 30  # 1 Go
        builder.fp16_mode = fp16_mode

        # Lire le fichier ONNX
        with open(onnx_file_path, 'rb') as f:
            if not parser.parse(f.read()):
                for i in range(parser.num_errors):
                    print(parser.get_error(i))
                return None

        # Créer engine
        engine = builder.build_cuda_engine(network)
        with open(engine_file_path, "wb") as f:
            f.write(engine.serialize())
        print(f"Engine sauvegardé : {engine_file_path}")
        return engine

if __name__ == "__main__":
    onnx_model = "yolov8n.onnx"
    engine_file = "yolov8n_fp16.engine"
    build_engine(onnx_model, engine_file)
