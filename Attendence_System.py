import cv2
import os
import numpy as np
import pandas as pd
from datetime import datetime, time
from fer import FER

# =========================
# CONFIG TIME WINDOW
# =========================
start_time = time(9, 30)   # 9:30 AM
end_time = time(10, 0)     # 10:00 AM

# =========================
# LOAD DATASET
# =========================
dataset_path = "dataset"

faces = []
labels = []
label_map = {}
label_id = 0

for person in os.listdir(dataset_path):
    person_path = os.path.join(dataset_path, person)

    if not os.path.isdir(person_path):
        continue

    label_map[label_id] = person

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)

        img = cv2.imread(img_path)
        if img is None:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces.append(gray)
        labels.append(label_id)

    label_id += 1

# =========================
# TRAIN MODEL (LBPH)
# =========================
model = cv2.face.LBPHFaceRecognizer_create()
model.train(faces, np.array(labels))

print("✅ Model trained successfully")

# =========================
# EMOTION DETECTOR
# =========================
emotion_detector = FER()

# =========================
# FACE DETECTOR
# =========================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# =========================
# ATTENDANCE LIST
# =========================
attendance = []

cap = cv2.VideoCapture(0)

print("📸 Press Q to stop")

# =========================
# CHECK TIME FUNCTION
# =========================
def is_within_time():
    current_time = datetime.now().time()
    return start_time <= current_time <= end_time

# =========================
# MAIN LOOP
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    current_time = datetime.now().time()

    # ❌ OUTSIDE TIME WINDOW
    if not is_within_time():
        cv2.putText(frame, "Attendance Active: 9:30 AM - 10:00 AM",
                    (30, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 255), 2)

        cv2.imshow("Attendance System", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue

    # =========================
    # INSIDE TIME WINDOW
    # =========================
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    detected_faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in detected_faces:
        face = gray[y:y+h, x:x+w]

        try:
            label, confidence = model.predict(face)
            name = label_map[label]
        except:
            name = "Unknown"

        # =========================
        # EMOTION DETECTION (FIXED)
        # =========================
        emotion_result = emotion_detector.detect_emotions(frame)

        emotion = "Neutral"
        if emotion_result:
            emotions = emotion_result[0]["emotions"]
            emotion = max(emotions, key=emotions.get)

        # =========================
        # MARK ATTENDANCE
        # =========================
        if name != "Unknown" and name not in [x["Name"] for x in attendance]:
            attendance.append({
                "Name": name,
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Emotion": emotion,
                "Status": "Present"
            })
            print(f"✅ {name} marked Present")

        # =========================
        # DRAW BOX
        # =========================
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f"{name} ({emotion})",
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2)

    cv2.imshow("Attendance System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =========================
# RELEASE CAMERA
# =========================
cap.release()
cv2.destroyAllWindows()

# =========================
# MARK ABSENT STUDENTS
# =========================
all_students = list(label_map.values())
present_students = [x["Name"] for x in attendance]

for student in all_students:
    if student not in present_students:
        attendance.append({
            "Name": student,
            "Time": "N/A",
            "Emotion": "N/A",
            "Status": "Absent"
        })
        print(f"❌ {student} marked Absent")

# =========================
# SAVE TO CSV
# =========================
df = pd.DataFrame(attendance)
df.to_csv("attendance.csv", index=False)

print("📁 Attendance saved to attendance.csv")