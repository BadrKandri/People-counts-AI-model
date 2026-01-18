from ultralytics import YOLO

# 1. Convertir le modèle Drone
model_drone = YOLO("models/visdrone_best.pt")
model_drone.export(format="onnx")  # Crée 'visdrone_best.onnx'

# 2. Convertir le modèle Humain
model_human = YOLO("models/crowdhuman_best.pt")
model_human.export(format="onnx")  # Crée 'crowdhuman_best.onnx'

print("✅ Conversion terminée ! Vérifie le dossier models/")