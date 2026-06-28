import cv2
import csv
import logging
from datetime import datetime
from ultralytics import YOLO

# ==================================================
# CẤU HÌNH
# ==================================================
MODEL_PATH = "runs/detect/port_gate_v1-7/weights/best.pt"
VIDEO_SOURCE = 0 # Đổi thành 0 nếu dùng webcam
ENTRY_LINE_Y    = 300
EXIT_LINE_Y     = 500
LANE_DIVIDER_X  = 640
VIOLATION_LIMIT = 10
CONFIDENCE      = 0.5
CLASS_NAMES     = {0: "Container", 1: "Truck", 2: "Forklift"}

# ==================================================
# LOGGING
# ==================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("port_monitor.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger(__name__)

# ==================================================
# GHI CSV
# ==================================================
def init_csv():
    for fname, headers in [
        ("log_events.csv",  ["timestamp","track_id","class","action"]),
        ("log_alerts.csv",  ["timestamp","track_id","class","error"]),
    ]:
        with open(fname, "a", newline="", encoding="utf-8") as f:
            if f.tell() == 0:
                csv.writer(f).writerow(headers)

def write_event(track_id, class_name, action):
    with open("log_events.csv", "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([datetime.now(), track_id, class_name, action])

def write_alert(track_id, class_name, error):
    with open("log_alerts.csv", "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([datetime.now(), track_id, class_name, error])

# ==================================================
# VẼ GIAO DIỆN
# ==================================================
def draw_ui(frame, counts):
    h, w = frame.shape[:2]
    cv2.line(frame, (0, ENTRY_LINE_Y), (w, ENTRY_LINE_Y), (0,255,0), 2)
    cv2.putText(frame, "ENTRY", (10, ENTRY_LINE_Y-8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
    cv2.line(frame, (0, EXIT_LINE_Y), (w, EXIT_LINE_Y), (0,0,255), 2)
    cv2.putText(frame, "EXIT", (10, EXIT_LINE_Y-8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
    cv2.line(frame, (LANE_DIVIDER_X,0), (LANE_DIVIDER_X,h), (0,255,255), 2)
    cv2.rectangle(frame, (0,0), (230,100), (0,0,0), -1)
    cv2.putText(frame, f"VAO : {counts['IN']}",       (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
    cv2.putText(frame, f"RA  : {counts['OUT']}",      (10,60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
    cv2.putText(frame, f"SAI LAN: {counts['WRONG_LANE']}", (10,90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

# ==================================================
# CHƯƠNG TRÌNH CHÍNH
# ==================================================
def main():
    init_csv()
    log.info("Đang load model...")
    model = YOLO(MODEL_PATH)
    log.info("Model sẵn sàng!")

    video = cv2.VideoCapture(VIDEO_SOURCE)
    if not video.isOpened():
        log.error("Không mở được video!")
        return

    track_states      = {}
    track_prev_y      = {}
    violation_counter = {}
    counts = {"IN": 0, "OUT": 0, "WRONG_LANE": 0}

    log.info("Bắt đầu xử lý. Nhấn Q để thoát.")

    while video.isOpened():
        success, frame = video.read()
        if not success:
            break

        results = model.track(
            frame,
            conf    = CONFIDENCE,
            tracker = "bytetrack.yaml",
            persist = True,
            verbose = False
        )

        if results[0].boxes.id is not None:
            boxes     = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            class_ids = results[0].boxes.cls.cpu().numpy().astype(int)

            for box, track_id, class_id in zip(boxes, track_ids, class_ids):
                x1, y1, x2, y2 = box
                class_name = CLASS_NAMES.get(class_id, "Unknown")
                center_x   = (x1 + x2) / 2
                center_y   = (y1 + y2) / 2

                if track_id not in track_states:
                    track_states[track_id]      = "UNKNOWN"
                    violation_counter[track_id] = 0

                prev_y = track_prev_y.get(track_id)
                if prev_y is not None:
                    if prev_y < ENTRY_LINE_Y <= center_y and track_states[track_id] != "ENTERED":
                        track_states[track_id] = "ENTERED"
                        counts["IN"] += 1
                        write_event(track_id, class_name, "IN")
                        log.info(f"[VÀO] {class_name} ID={track_id}")

                    elif prev_y < EXIT_LINE_Y <= center_y and track_states[track_id] != "EXITED":
                        track_states[track_id] = "EXITED"
                        counts["OUT"] += 1
                        write_event(track_id, class_name, "OUT")
                        log.info(f"[RA] {class_name} ID={track_id}")

                track_prev_y[track_id] = center_y

                if class_name == "Forklift":
                    if center_x > LANE_DIVIDER_X:
                        violation_counter[track_id] += 1
                    else:
                        violation_counter[track_id] = 0

                    if violation_counter[track_id] == VIOLATION_LIMIT:
                        counts["WRONG_LANE"] += 1
                        write_alert(track_id, class_name, "WRONG_LANE")
                        log.warning(f"[SAI LÀN] Forklift ID={track_id}")

                    if violation_counter[track_id] >= VIOLATION_LIMIT:
                        cv2.putText(frame, "CANH BAO: SAI LAN!",
                                    (int(x1), int(y1)-15),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

                color = (0,0,255) if (class_name=="Forklift" and
                         violation_counter[track_id] >= VIOLATION_LIMIT) else (0,255,0)
                cv2.rectangle(frame, (int(x1),int(y1)), (int(x2),int(y2)), color, 2)
                cv2.putText(frame, f"{class_name} #{track_id}",
                            (int(x1), int(y1)-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                cv2.circle(frame, (int(center_x),int(center_y)), 4, (255,0,0), -1)

        draw_ui(frame, counts)
        cv2.imshow("Port Gate Monitor", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    video.release()
    cv2.destroyAllWindows()
    log.info(f"Kết quả cuối: Vào={counts['IN']} | Ra={counts['OUT']} | Sai làn={counts['WRONG_LANE']}")

if __name__ == "__main__":
    main()