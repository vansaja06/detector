import cv2
import time
import os
from ultralytics import YOLO
from alarm import play_alarm
import threading

model = YOLO("runs/detect/train-3/weights/best.pt")

cap = cv2.VideoCapture(0)

save_dir = "alerts"
os.makedirs(save_dir, exist_ok=True)

cooldown = 5  # biar tidak spam alarm
last_trigger = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    results = model(frame)

    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])

            if conf > 0.5:
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

                cv2.putText(
                    frame,
                    f"SMOKING {conf:.2f}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2
                )

                now = time.time()

                if now - last_trigger > cooldown:
                    last_trigger = now

                    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

                    cv2.putText(
                        frame,
                        timestamp,
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),
                        2
                    )

                    filename = f"{save_dir}/smoking_{int(now)}.jpg"
                    cv2.imwrite(filename, frame)

                    print(f"[ALERT] Bukti tersimpan: {filename}")

                    threading.Thread(
                        target=play_alarm,
                        daemon=True
                    ).start()

    cv2.imshow("Smoking Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()