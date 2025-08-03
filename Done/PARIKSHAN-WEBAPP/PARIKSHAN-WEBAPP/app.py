# 📌 Importing necessary libraries
from flask import Flask, render_template, request, send_from_directory
import random
import os
import cv2
from werkzeug.utils import secure_filename
from functions import (
    img_predict,  # 🌱 Crop Disease Prediction Function
    get_diseases_classes,  # 📋 Get Disease Classes for Crop
    get_crop_recommendation,  # 🌾 Crop Recommendation Function
    get_fertilizer_recommendation,  # 🧪 Fertilizer Recommendation Function
    soil_types,  # 🏜️ Soil Types List
    Crop_types,  # 🌿 Crop Types List
    crop_list,  # 🏡 Available Crops List
)

# 📌 Initialize Flask App
app = Flask(__name__)

# 🛠️ Set a secret key for session security
app.config['SECRET_KEY'] = os.urandom(24)

# 📂 Upload folder setup
UPLOAD_FOLDER = os.path.join(os.getcwd(), 'uploads')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# 📂 Ensure upload directory exists
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# 👤 Load OpenCV's Haar Cascade Classifier for Face Detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# 🧐 Function to detect human faces in an image
def detect_human_face(image_path):
    """Check if an image contains a human face"""
    try:
        img = cv2.imread(image_path)  # 📷 Load image
        if img is None:
            return False  # If image is invalid, assume no face
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # 🏴 Convert to grayscale
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        return len(faces) > 0  # ✅ Returns True if face detected
    except Exception as e:
        print("Error in face detection:", e)
        return False  # ❌ If error, assume no face

# 🏠 Route for Home Page
@app.route('/', methods=['GET', 'POST'])
def index():
    return render_template('index.html')

# 🌾 Crop Recommendation Route
@app.route('/crop-recommendation', methods=['GET', 'POST'])
def crop_recommendation():
    if request.method == "POST":
        try:
            # 🌟 Extract form values and convert to float
            to_predict_list = list(map(float, request.form.values()))
            # 📊 Get crop recommendation from ML model
            result = get_crop_recommendation(to_predict_list)
            return render_template("recommend_result.html", result=result)
        except Exception as e:
            # ❌ Show error message if exception occurs
            return render_template("error.html", error_message=str(e))
    return render_template('crop-recommend.html')

# 🧪 Fertilizer Recommendation Route
@app.route('/fertilizer-recommendation', methods=['GET', 'POST'])
def fertilizer_recommendation():
    if request.method == "POST":
        try:
            # 🌱 Extract user inputs and split into numerical & categorical features
            to_predict_list = list(map(float, request.form.values()))
            num_features = to_predict_list[:-2]  # 📊 Numerical features
            cat_features = to_predict_list[-2:]  # 🏷️ Categorical features
            # 📊 Get fertilizer recommendation
            result = get_fertilizer_recommendation(num_features, cat_features)
            return render_template("recommend_result.html", result=result)
        except Exception as e:
            # ❌ Show error message if exception occurs
            return render_template("error.html", error_message=str(e))
    return render_template('fertilizer-recommend.html', soil_types=enumerate(soil_types), crop_types=enumerate(Crop_types))

# 🍂 Crop Disease Detection Route
@app.route('/crop-disease', methods=['POST', 'GET'])
def find_crop_disease():
    if request.method == "GET":
        return render_template('crop-disease.html', crops=crop_list)
    
    try:
        # 📥 Get uploaded file and crop name
        file = request.files.get("file")
        crop = request.form.get("crop")

        # 🚨 Check if file is uploaded
        if not file or file.filename == "":
            return render_template("error.html", error_message="❌ No file uploaded. Please select an image.")

        # 🚨 Check if crop is selected
        if not crop:
            return render_template("error.html", error_message="❌ No crop selected. Please choose a crop.")

        # 🛠️ Securely save uploaded file
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        # 🚨 Check for human face in image
        if detect_human_face(file_path):
            os.remove(file_path)  # ❌ Delete image to prevent incorrect prediction
            return render_template("error.html", error_message="❌ Human face detected! Please upload a valid crop image.")

        # 🧠 Predict disease using model
        predictions, confidence, error = img_predict(file_path, crop)
        
        if error:
            os.remove(file_path)
            return render_template("error.html", error_message=error)

        return render_template(
            'disease-prediction-result.html',
            image_file_name=filename,
            predictions=predictions,
            crop=crop,
            confidence=confidence
        )

    except Exception as e:
        return render_template("error.html", error_message=f"⚠️ An error occurred: {str(e)}")

# 📂 Route to serve uploaded images
@app.route('/uploads/<filename>')
def send_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

# 🚀 Run Flask App
if __name__ == '__main__':
    app.run(debug=True)
