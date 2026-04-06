import cv2
import os
import time

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def collect(label, count=200):
    save_dir = f"data/{label}"
    os.makedirs(save_dir, exist_ok=True)
    cap = cv2.VideoCapture(0)
    saved = 0
    print(f"Collecting {label} samples. Press SPACE to start, Q to quit.")

    started = False
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            if started:
                face = frame[y:y+h, x:x+w]
                face = cv2.resize(face, (224, 224))
                cv2.imwrite(f"{save_dir}/{saved}.jpg", face)
                saved += 1

        cv2.putText(frame, f"Label: {label} | Saved: {saved}/{count}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, "SPACE=Start Q=Quit",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.imshow("Data Collection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            started = True
        if key == ord('q') or saved >= count:
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {saved} images to {save_dir}")

# Collect real faces first
collect("real", 200)

# Then fake
print("\nNow hold a PHOTO in front of the camera!")
time.sleep(3)
collect("fake", 200)