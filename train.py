from ultralytics import YOLO

# pakai model kecil dulu biar ringan
model = YOLO("yolov8n.pt")

# training
model.train(
    data="data.yaml",
    epochs=10,
    imgsz=640,
    batch=8
)