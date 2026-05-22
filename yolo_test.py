from ultralytics import YOLO

model = YOLO("yolov8n.pt")

results = model.predict(
    source="https://static.wikia.nocookie.net/dayz_gamepedia/images/0/0e/Survivor_male.png",
    conf=0.25,
    show=True
)