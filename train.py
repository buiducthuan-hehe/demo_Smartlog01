from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("yolov8n.pt")

    results = model.train(
        data     = "port_data.yaml",
        epochs   = 100,
        imgsz    = 640,
        batch    = 16,
        device   = 0,
        name     = "port_gate_v1",
        patience = 20,
        workers  = 0,
    )

    print("Train xong! Model lưu tại: runs/detect/port_gate_v1/weights/best.pt")