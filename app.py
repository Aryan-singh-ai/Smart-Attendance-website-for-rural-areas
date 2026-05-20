import os
import csv
import time
import datetime
import shutil
import threading
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from flask import Flask, render_template, Response, request, jsonify

app = Flask(__name__)

# Configurable Desktop storage folder
BASE_DATA_DIR = r"C:\Users\anjal\OneDrive\Desktop\imgdata"

# Auto-initialize paths on server startup
def init_storage():
    os.makedirs(os.path.join(BASE_DATA_DIR, "StudentDetails"), exist_ok=True)
    os.makedirs(os.path.join(BASE_DATA_DIR, "TrainingImage"), exist_ok=True)
    os.makedirs(os.path.join(BASE_DATA_DIR, "TrainingImageLabel"), exist_ok=True)
    os.makedirs(os.path.join(BASE_DATA_DIR, "Attendance"), exist_ok=True)
    
    # Self-heal Haar Cascade file in local directory
    if not os.path.isfile("haarcascade_frontalface_default.xml"):
        if os.path.isfile("src/haarcascade_frontalface_default.xml"):
            shutil.copy("src/haarcascade_frontalface_default.xml", "haarcascade_frontalface_default.xml")
        elif os.path.isfile("src\\haarcascade_frontalface_default.xml"):
            shutil.copy("src\\haarcascade_frontalface_default.xml", "haarcascade_frontalface_default.xml")

init_storage()

# Thread-safe Camera Wrapper
class SafeCameraStream:
    def __init__(self):
        self.video = None
        self.lock = threading.Lock()
        self.active_mode = None  # "attendance", "register", or None

    def start(self):
        with self.lock:
            if self.video is None:
                # DirectShow is faster and more stable on Windows
                self.video = cv2.VideoCapture(0, cv2.CAP_DSHOW)
                if not self.video.isOpened():
                    self.video = cv2.VideoCapture(0)  # standard fallback
            return self.video

    def stop(self):
        with self.lock:
            if self.video is not None:
                self.video.release()
                self.video = None
            self.active_mode = None

camera = SafeCameraStream()

# --- HELPER FUNCTIONS ---

def log_activity(log_type, message):
    log_path = os.path.join(BASE_DATA_DIR, "Activity_Logs.csv")
    exists = os.path.isfile(log_path)
    
    ts = time.time()
    date_str = datetime.datetime.fromtimestamp(ts).strftime('%d-%m-%Y')
    time_str = datetime.datetime.fromtimestamp(ts).strftime('%I:%M:%S %p')
    
    try:
        with open(log_path, 'a+', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            if not exists:
                writer.writerow(['Date', 'Time', 'Type', 'Message'])
            writer.writerow([date_str, time_str, log_type, message])
        print(f"Logged activity: [{log_type}] {message}")
    except Exception as e:
        print(f"Failed to write to Activity_Logs.csv: {e}")

def validate_or_register_password(entered_pass):
    psd_path = os.path.join(BASE_DATA_DIR, "TrainingImageLabel", "psd.txt")
    if os.path.isfile(psd_path):
        try:
            with open(psd_path, "r") as f:
                saved = f.read().strip()
            return saved == entered_pass, None
        except Exception as e:
            return False, f"Credential read error: {e}"
    else:
        # First-time password registration
        try:
            with open(psd_path, "w") as f:
                f.write(entered_pass)
            return True, "Credentials registered successfully!"
        except Exception as e:
            return False, f"Credential write error: {e}"

def get_images_and_labels(path):
    image_paths = [os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    faces = []
    ids = []
    for image_path in image_paths:
        try:
            pil_img = Image.open(image_path).convert('L')
            image_np = np.array(pil_img, 'uint8')
            # Extract serial number from standard filename format: Name.Serial.ID.Sample.jpg
            file_serial = int(os.path.split(image_path)[-1].split(".")[1])
            faces.append(image_np)
            ids.append(file_serial)
        except Exception as e:
            print(f"Skipping biometric profile image {image_path}: {e}")
    return faces, ids

# --- STREAM GENERATORS ---

def gen_register_stream(student_id, student_name):
    cam = camera.start()
    camera.active_mode = "register"

    csv_path = os.path.join(BASE_DATA_DIR, "StudentDetails", "StudentDetails.csv")
    columns = ['SERIAL NO.', '', 'ID', '', 'NAME']
    serial = 1
    
    # Calculate unique serial number
    if os.path.isfile(csv_path):
        try:
            with open(csv_path, 'r') as csvFile1:
                reader1 = csv.reader(csvFile1)
                serial = sum(1 for _ in reader1)
            serial = (serial // 2)
            if serial < 1:
                serial = 1
        except Exception as e:
            print("CSV read error:", e)
    else:
        try:
            with open(csv_path, 'a+', newline='') as csvFile1:
                writer = csv.writer(csvFile1)
                writer.writerow(columns)
        except Exception as e:
            print("CSV init error:", e)

    detector = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
    sample_num = 0

    while camera.active_mode == "register" and sample_num <= 100:
        ret, img = cam.read()
        if not ret:
            break

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
            sample_num += 1

            img_filename = f"{student_name}.{serial}.{student_id}.{sample_num}.jpg"
            img_path = os.path.join(BASE_DATA_DIR, "TrainingImage", img_filename)
            cv2.imwrite(img_path, gray[y:y + h, x:x + w])

            cv2.putText(img, f"Biometric Snaps: {sample_num}/100", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 252, 202), 2)

        ret, jpeg = cv2.imencode('.jpg', img)
        if not ret:
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n\r\n')

    # Save database entry
    if sample_num > 100:
        try:
            with open(csv_path, 'a+', newline='') as csvFile:
                writer = csv.writer(csvFile)
                writer.writerow([serial, '', student_id, '', student_name])
            log_activity("registration", f"{student_name} id: {student_id} registered.")
        except Exception as e:
            print("Failed to save student profile database entry:", e)

    camera.stop()

def gen_attendance_stream():
    cam = camera.start()
    camera.active_mode = "attendance"

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    trainer_path = os.path.join(BASE_DATA_DIR, "TrainingImageLabel", "Trainner.yml")

    if not os.path.isfile(trainer_path):
        while camera.active_mode == "attendance":
            ret, img = cam.read()
            if not ret:
                break
            cv2.putText(img, "TRAINER MODEL MISSING! Save Profile first.", (30, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            ret, jpeg = cv2.imencode('.jpg', img)
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n\r\n')
        camera.stop()
        return

    try:
        recognizer.read(trainer_path)
    except Exception as e:
        print("Failed to load trainer model:", e)
        camera.stop()
        return

    face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
    details_path = os.path.join(BASE_DATA_DIR, "StudentDetails", "StudentDetails.csv")
    df = None
    if os.path.isfile(details_path):
        try:
            df = pd.read_csv(details_path)
        except Exception as e:
            print("Failed to load student details database:", e)

    detected_attendance = {}
    col_names = ['Id', '', 'Name', '', 'Date', '', 'Time']

    try:
        while camera.active_mode == "attendance":
            ret, im = cam.read()
            if not ret:
                break

            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.2, 5)

            for (x, y, w, h) in faces:
                serial, conf = recognizer.predict(gray[y:y + h, x:x + w])

                is_registered = False
                student_name = "Unknown"
                ID_str = ""

                if conf < 50 and df is not None:
                    try:
                        aa = df.loc[df['SERIAL NO.'] == serial]['NAME'].values
                        ID = df.loc[df['SERIAL NO.'] == serial]['ID'].values
                        if len(ID) > 0 and len(aa) > 0:
                            ID_str = str(ID[0])
                            student_name = str(aa[0])
                            is_registered = True
                    except Exception as e:
                        print("Error predicting biometric identity:", e)

                if is_registered:
                    # Draw green bounding box for registered candidate
                    cv2.rectangle(im, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    # Overlay green text "Name - Attendance Marked"
                    cv2.putText(im, f"{student_name} - Attendance Marked", (x, y - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    # Record attendance if not already marked today
                    ts = time.time()
                    date_str = datetime.datetime.fromtimestamp(ts).strftime('%d-%m-%Y')
                    time_str = datetime.datetime.fromtimestamp(ts).strftime('%I:%M:%S %p')

                    att_path = os.path.join(BASE_DATA_DIR, "Attendance", f"Attendance_{date_str}.csv")
                    exists = os.path.isfile(att_path)
                    existing_ids = set()
                    if exists:
                        try:
                            with open(att_path, 'r') as csvFile1:
                                reader = csv.reader(csvFile1)
                                next(reader, None)
                                for row in reader:
                                    if row and len(row) > 0:
                                        existing_ids.add(row[0])
                        except Exception as e:
                            print("Failed to read existing attendance register:", e)

                    if ID_str not in existing_ids:
                        try:
                            # 1. Write to daily Attendance CSV
                            with open(att_path, 'a+', newline='') as csvFile1:
                                writer = csv.writer(csvFile1)
                                if not exists:
                                    writer.writerow(col_names)
                                writer.writerow([ID_str, '', student_name, '', date_str, '', time_str])
                            print(f"Recorded attendance immediately: {student_name} ({ID_str})")
                            
                            # 2. Write to unified Activity logs CSV
                            log_activity("attendance", f"{student_name} student with id:{ID_str} is present.")
                        except Exception as e:
                            print("Failed to append attendance logs:", e)
                else:
                    # Draw red bounding box for unregistered candidate
                    cv2.rectangle(im, (x, y), (x + w, y + h), (0, 0, 255), 2)
                    # Overlay red text "Not Registered"
                    cv2.putText(im, "Not Registered", (x, y - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            ret, jpeg = cv2.imencode('.jpg', im)
            if not ret:
                continue
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n\r\n')
    finally:
        camera.stop()


# --- FLASK WEB ROUTING ---

@app.route('/')
def dashboard():
    return render_template('index.html')

@app.route('/video_feed/attendance')
def video_feed_attendance():
    return Response(gen_attendance_stream(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/video_feed/register/<student_id>/<student_name>')
def video_feed_register(student_id, student_name):
    return Response(gen_register_stream(student_id, student_name),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/stop_camera')
def api_stop_camera():
    camera.stop()
    return jsonify({"status": "success"})

@app.route('/api/validate_password', methods=['POST'])
def api_validate_password():
    data = request.json or {}
    password = data.get("password", "")
    ok, msg = validate_or_register_password(password)
    if ok:
        return jsonify({"status": "success", "message": msg or "Password validated."})
    return jsonify({"status": "error", "message": msg or "Incorrect old password."})

@app.route('/api/train_profile', methods=['POST'])
def api_train_profile():
    data = request.json or {}
    password = data.get("password", "")
    ok, _ = validate_or_register_password(password)
    if not ok:
        return jsonify({"status": "error", "message": "Incorrect password!"}), 403

    train_img_dir = os.path.join(BASE_DATA_DIR, "TrainingImage")
    faces, ids = get_images_and_labels(train_img_dir)
    
    if not faces:
        return jsonify({"status": "error", "message": "No registration snapshots found to compile!"})

    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.train(faces, np.array(ids))
        trainer_path = os.path.join(BASE_DATA_DIR, "TrainingImageLabel", "Trainner.yml")
        recognizer.save(trainer_path)
        return jsonify({"status": "success", "message": "Profile compiled and deep model compiled."})
    except Exception as e:
        return jsonify({"status": "error", "message": f"Biometric calculation error: {e}"})

@app.route('/api/send_email', methods=['POST'])
def api_send_email():
    data = request.json or {}
    recipient = data.get("email", "")
    if not recipient:
        return jsonify({"status": "error", "message": "Invalid recipient email address."}), 400

    ts = time.time()
    date_str = datetime.datetime.fromtimestamp(ts).strftime('%d-%m-%Y')
    att_filename = f"Attendance_{date_str}.csv"
    att_path = os.path.join(BASE_DATA_DIR, "Attendance", att_filename)

    if not os.path.isfile(att_path):
        return jsonify({"status": "error", "message": "No attendance log exists for today yet!"}), 404

    # Get credentials from request JSON if entered in the UI, else use placeholders
    from_email = data.get("sender_email", "").strip() or "yourmail@X_mail.com"
    password = data.get("sender_password", "").strip() or "your password"

    msg = MIMEMultipart()
    msg['From'] = from_email
    msg['To'] = recipient
    msg['Subject'] = f"Today's Attendance Report - {date_str}"
    msg.attach(MIMEText(f"Attached is the attendance sheet for {date_str}.", 'plain'))

    try:
        with open(att_path, "rb") as attachment:
            part = MIMEBase('application', 'octet-stream')
            part.set_payload(attachment.read())
            encoders.encode_base64(part)
            part.add_header('Content-Disposition', f"attachment; filename= {att_filename}")
            msg.attach(part)

        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(from_email, password)
        server.sendmail(from_email, recipient, msg.as_string())
        server.quit()
        return jsonify({"status": "success", "message": "Attendance logs emailed."})
    except Exception as e:
        print("SMTP authentication issue:", e)
        error_msg = str(e)
        if "Authentication failed" in error_msg or "Username and Password not accepted" in error_msg or "535" in error_msg:
            error_msg = "Gmail SMTP login rejected. Make sure you entered your correct Gmail address and 16-character App Password (not your standard email password)."
        return jsonify({
            "status": "error", 
            "message": f"Mailing failed: {error_msg}"
        }), 500


@app.route('/api/stats')
def api_stats():
    csv_path = os.path.join(BASE_DATA_DIR, "StudentDetails", "StudentDetails.csv")
    total = 0
    if os.path.isfile(csv_path):
        try:
            with open(csv_path, 'r') as f:
                reader = csv.reader(f)
                total = sum(1 for _ in reader)
            total = (total // 2) - 1
            if total < 0:
                total = 0
        except Exception as e:
            print(e)
    return jsonify({"total_registrations": total})

@app.route('/api/logs')
def api_logs():
    log_path = os.path.join(BASE_DATA_DIR, "Activity_Logs.csv")
    logs = []
    
    if os.path.isfile(log_path):
        try:
            with open(log_path, 'r', encoding='utf-8') as f:
                reader = csv.reader(f)
                next(reader, None)  # skip header
                for row in reader:
                    if row and len(row) >= 4:
                        # Row layout: Date, Time, Type, Message
                        logs.append({
                            "date": row[0],
                            "time": row[1],
                            "type": row[2],
                            "message": row[3]
                        })
        except Exception as e:
            print("Failed to read activity logs:", e)
            
    return jsonify({"logs": logs[::-1]})  # Reverse to show newest logs first

@app.route('/api/wipe/<type>', methods=['DELETE'])
def api_wipe(type):
    if type == "images":
        img_dir = os.path.join(BASE_DATA_DIR, "TrainingImage")
        if os.path.exists(img_dir):
            for file in os.listdir(img_dir):
                file_path = os.path.join(img_dir, file)
                try:
                    os.remove(file_path)
                except Exception as e:
                    print(e)
            return jsonify({"status": "success", "message": "Biometric face snapshot database completely wiped."})
        return jsonify({"status": "error", "message": "Snapshot directory not found."}), 404
        
    elif type == "registration":
        csv_path = os.path.join(BASE_DATA_DIR, "StudentDetails", "StudentDetails.csv")
        if os.path.isfile(csv_path):
            try:
                os.remove(csv_path)
                return jsonify({"status": "success", "message": "Student enrollment database deleted."})
            except Exception as e:
                return jsonify({"status": "error", "message": f"Delete failed: {e}"})
        return jsonify({"status": "error", "message": "Student register CSV not found."}), 404
        
    elif type == "attendance":
        ts = time.time()
        date_str = datetime.datetime.fromtimestamp(ts).strftime('%d-%m-%Y')
        att_path = os.path.join(BASE_DATA_DIR, "Attendance", f"Attendance_{date_str}.csv")
        log_path = os.path.join(BASE_DATA_DIR, "Activity_Logs.csv")
        
        deleted_something = False
        
        if os.path.isfile(att_path):
            try:
                os.remove(att_path)
                deleted_something = True
            except Exception as e:
                print(f"Failed to delete daily attendance: {e}")
                
        if os.path.isfile(log_path):
            try:
                os.remove(log_path)
                deleted_something = True
            except Exception as e:
                print(f"Failed to delete activity logs: {e}")
                
        if deleted_something:
            return jsonify({"status": "success", "message": "Today's register and Activity Logs wiped successfully."})
        return jsonify({"status": "error", "message": "No logs exist to wipe."}), 404
        
    return jsonify({"status": "error", "message": "Invalid clean action."}), 400

if __name__ == '__main__':
    # Localhost server activation
    app.run(host='127.0.0.1', port=5000, debug=True)
