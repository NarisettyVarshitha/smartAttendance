from flask import Flask, render_template, Response, request
import cv2
import os
import numpy as np

from datetime import datetime

app = Flask(__name__)

# -------------------- CAMERA SETUP --------------------
camera = cv2.VideoCapture(0)
# Load trained face recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("models/face_model.yml")

# Load labels
label_map = np.load("models/labels.npy", allow_pickle=True).item()

attendance = {}


# Face detection cascade
face_cascade = cv2.CascadeClassifier("models/haarcascade_frontalface_default.xml")

# Folder to save student images
dataset_path = "dataset"
if not os.path.exists(dataset_path):
    os.makedirs(dataset_path)

# -------------------- LIVE CAMERA WITH FACE DETECTION --------------------
def gen_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]
            label, confidence = recognizer.predict(face)

            if confidence < 70:
                student = label_map[label]
                attendance[student] = "Present"
                text = student
                color = (0, 255, 0)
            else:
                text = "Unknown"
                color = (0, 0, 255)

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, text, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route("/")
def index():
    return render_template("camera.html")

@app.route("/attendance")
def attendance_page():
    return render_template(
        "attendance.html",
        attendance=attendance,
        time=datetime.now()
    )


@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# -------------------- STUDENT REGISTRATION --------------------
@app.route("/register_student", methods=['GET', 'POST'])
def register_student():
    if request.method == "POST":
        branch = request.form['branch'].strip().upper()
        section = request.form['section'].strip().upper()
        roll = request.form['roll'].strip()

        folder_name = f"{branch}_{section}_{roll}"
        student_folder = os.path.join(dataset_path, folder_name)

        if not os.path.exists(student_folder):
            os.makedirs(student_folder)

        # Capture 10 images of student
        count = 0
        while count < 10:
            success, frame = camera.read()
            if not success:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Show rectangle around face while capturing
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            cv2.imshow("Capture Student Faces - Press q to skip", frame)
            key = cv2.waitKey(500)  # Capture every 0.5 sec

            # Save face image in dataset
            img_name = os.path.join(student_folder, f"img{count+1}.jpg")
            cv2.imwrite(img_name, gray)
            count += 1

        cv2.destroyAllWindows()
        return f"Captured 10 images for {folder_name}"

    return render_template("register.html")
# -------------------------------------------------------------

if __name__ == "__main__":
    app.run(debug=True)
