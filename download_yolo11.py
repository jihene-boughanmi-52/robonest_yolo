from ultralytics import YOLO

# Charger YOLO11 nano (détection)
model = YOLO("yolo11n.pt")

print("Modèle chargé ! Chemin :", model.model) 
