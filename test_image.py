import os, random, cv2
from ultralytics import YOLO

MODEL_PATH  = "runs/detect/port_gate_v1-7/weights/best.pt"
CLASS_NAMES = {0: "Container", 1: "Truck", 2: "Forklift"}

model = YOLO(MODEL_PATH)

# Tự động lấy 1 ảnh random từ thư mục val
imgs     = os.listdir("dataset/images/val")
img_file = random.choice(imgs)
img_path = f"dataset/images/val/{img_file}"

print(f"Đang test ảnh: {img_file}")

# Nhận diện
results = model(img_path, conf=0.5)

# Vẽ kết quả
image = cv2.imread(img_path)
for box in results[0].boxes:
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    class_id   = int(box.cls[0])
    confidence = float(box.conf[0])
    label      = CLASS_NAMES.get(class_id, "Unknown")

    cv2.rectangle(image, (x1,y1), (x2,y2), (0,255,0), 2)
    cv2.putText(image, f"{label} {confidence:.0%}",
                (x1, y1-8), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0,255,0), 2)
    print(f"Phát hiện: {label} - Độ chính xác: {confidence:.0%}")

cv2.imshow("Ket qua nhan dien", image)
cv2.waitKey(0)   # Nhấn phím bất kỳ để tắt ảnh
cv2.destroyAllWindows()