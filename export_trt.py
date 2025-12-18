from ultralytics import YOLO

print("Export en cours…")
model = YOLO("yolo11n.pt")

# Export TensorRT (.engine), FP16 recommandé sur Jetson
model.export(format="engine", precision="FP16")
print("Export terminé !")
