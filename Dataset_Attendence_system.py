import cv2
import os

name = input("Enter student name: ")

path = f"dataset/{name}"
os.makedirs(path, exist_ok=True)

cap = cv2.VideoCapture(0)

count = 0

print("Press 's' to save, 'q' to quit")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Camera error")
        break

    cv2.imshow("Capture Dataset", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('s'):
        img_name = f"{path}/{count}.jpg"
        cv2.imwrite(img_name, frame)
        print(f"Saved: {img_name}")
        count += 1

    elif key == ord('q'):
        print("Exiting...")
        break

cap.release()
cv2.destroyAllWindows()

print("Dataset collection completed!")