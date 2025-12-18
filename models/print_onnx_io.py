import onnx

model = onnx.load("yolo11n.onnx")
graph = model.graph

print("Inputs:")
for i in graph.input:
    print(f"  name: {i.name} shape:", [dim.dim_value for dim in i.type.tensor_type.shape.dim])

print("\nOutputs:")
for o in graph.output:
    print(f"  name: {o.name} shape:", [dim.dim_value for dim in o.type.tensor_type.shape.dim])
