import cv2
import os
import numpy as np

dataset_path = "dataset"
face_cascade = cv2.CascadeClassifier(
    "models/haarcascade_frontalface_default.xml"
)

faces = []
labels = []
label_map = {}
current_label = 0

for student in os.listdir(dataset_path):
    student_path = os.path.join(dataset_path, student)
    if not os.path.isdir(student_path):
        continue

    label_map[current_label] = student

    for img_name in os.listdir(student_path):
        img_path = os.path.join(student_path, img_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        detected_faces = face_cascade.detectMultiScale(img, 1.3, 5)
        for (x, y, w, h) in detected_faces:
            faces.append(img[y:y+h, x:x+w])
            labels.append(current_label)

    current_label += 1

model = cv2.face.LBPHFaceRecognizer_create()
model.train(faces, np.array(labels))

model.save("models/face_model.yml")

# Save label mapping
np.save("models/labels.npy", label_map)

print("✅ Training completed successfully!")
